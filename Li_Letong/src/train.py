import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .config import ID2SENTIMENT, TrainConfig, resolve_model_name
from .dataset import CachedSentimentDataset, collate_batch, load_jsonl
from .inference import decode_emotion_probs, decode_sentiment_labels, tune_inference_params
from .metrics import evaluate_task12, normalize_emotion_probs
from .model import DualHeadXLMRoberta, compute_loss
from .utils import (
    build_weighted_sampler,
    compute_class_weights,
    configure_cuda,
    get_device,
    print_device_info,
    save_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train XLM-RoBERTa dual-head model for BCCL-CSA")
    parser.add_argument("--task", choices=["task1_zh", "task1_en", "task2_zh2en", "task2_en2zh", "joint"], required=True)
    parser.add_argument("--model_name", default="xlm-roberta-large")
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None, help="已弃用，请用 config 中 encoder_lr/head_lr")
    parser.add_argument("--num_epochs", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=None, help="Windows 建议 0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_fp16", action="store_true")
    parser.add_argument("--low_vram", action="store_true", help="gradient checkpointing + 更小 eval batch")
    return parser.parse_args()


def resolve_paths(task: str, data_root: Path) -> dict[str, Path]:
    task1 = data_root / "task1"
    task2 = data_root / "task2"
    mapping = {
        "task1_zh": {
            "train": task1 / "zh_train.jsonl",
            "dev": task1 / "zh_dev.jsonl",
        },
        "task1_en": {
            "train": task1 / "en_train.jsonl",
            "dev": task1 / "en_dev.jsonl",
        },
        "task2_zh2en": {
            "train": task2 / "train_zh.jsonl",
            "dev": task2 / "dev_en.jsonl",
        },
        "task2_en2zh": {
            "train": task2 / "train_en.jsonl",
            "dev": task2 / "dev_zh.jsonl",
        },
        "joint": {
            "train": None,
            "dev": None,
        },
    }
    if task == "joint":
        mapping["joint"]["train"] = task1 / "zh_train.jsonl"
        mapping["joint"]["dev"] = task1 / "zh_dev.jsonl"
        mapping["joint"]["dev_en"] = task1 / "en_dev.jsonl"
    return mapping[task]


@torch.no_grad()
def collect_dev_outputs(model, dataloader, device) -> dict:
    model.eval()
    sentiment_logits_list, emotion_logits_list = [], []
    true_labels, true_emotions = [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        sentiment_logits_list.append(outputs["sentiment_logits"].cpu().numpy())
        emotion_logits_list.append(outputs["emotion_logits"].cpu().numpy())
        true_labels.extend(ID2SENTIMENT[int(x)] for x in batch["sentiment_label"].numpy())
        true_emotions.append(batch["emotion_target"].numpy())

    return {
        "sentiment_logits": np.vstack(sentiment_logits_list),
        "emotion_logits": np.vstack(emotion_logits_list),
        "true_labels": true_labels,
        "true_emotions": normalize_emotion_probs(np.vstack(true_emotions)),
    }


def evaluate_with_params(dev_outputs: dict, cfg: TrainConfig, inference_config: dict | None = None) -> dict[str, float]:
    if inference_config is None:
        pred_labels, _ = decode_sentiment_labels(dev_outputs["sentiment_logits"], neutral_penalty=0.0)
        pred_emotions = decode_emotion_probs(dev_outputs["emotion_logits"], temperature=1.0)
    else:
        pred_labels, _ = decode_sentiment_labels(
            dev_outputs["sentiment_logits"],
            neutral_penalty=inference_config["neutral_penalty"],
        )
        pred_emotions = decode_emotion_probs(
            dev_outputs["emotion_logits"],
            temperature=inference_config["emotion_temperature"],
        )
    return evaluate_task12(pred_labels, dev_outputs["true_labels"], pred_emotions, dev_outputs["true_emotions"])


@torch.no_grad()
def run_evaluation(model, dataloader, device, cfg: TrainConfig) -> tuple[dict[str, float], dict]:
    dev_outputs = collect_dev_outputs(model, dataloader, device)
    inference_config = tune_inference_params(
        dev_outputs["sentiment_logits"],
        dev_outputs["emotion_logits"],
        dev_outputs["true_labels"],
        dev_outputs["true_emotions"],
        cfg=cfg,
    )
    metrics = evaluate_with_params(dev_outputs, cfg, inference_config)
    return metrics, inference_config


def train_one_task(args: argparse.Namespace) -> None:
    cfg = TrainConfig()
    data_root = args.data_root or cfg.data_root
    output_dir = args.output_dir or (cfg.output_dir / args.task)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_length = args.max_length if args.max_length is not None else cfg.max_length
    batch_size = args.batch_size if args.batch_size is not None else cfg.batch_size
    eval_batch_size = args.eval_batch_size if args.eval_batch_size is not None else cfg.eval_batch_size
    num_workers = args.num_workers if args.num_workers is not None else cfg.num_workers
    use_grad_ckpt = cfg.use_gradient_checkpointing or args.low_vram
    if args.low_vram:
        batch_size = min(batch_size, 2)
        eval_batch_size = min(eval_batch_size, 4)

    set_seed(args.seed)
    configure_cuda()
    device = get_device()
    print_device_info(device)
    paths = resolve_paths(args.task, data_root)

    train_records = load_jsonl(paths["train"])
    dev_records = load_jsonl(paths["dev"])
    if args.task == "joint":
        train_records += load_jsonl(data_root / "task1" / "en_train.jsonl")
        dev_records += load_jsonl(paths["dev_en"])

    tokenizer = AutoTokenizer.from_pretrained(resolve_model_name(args.model_name))
    model = DualHeadXLMRoberta(model_name=resolve_model_name(args.model_name)).to(device)
    if use_grad_ckpt and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable()
        print("Gradient checkpointing: on")
    else:
        print("Gradient checkpointing: off")

    class_weights = compute_class_weights(train_records, device)

    print(f"Pre-tokenizing {len(train_records)} train + {len(dev_records)} dev samples ...")
    train_dataset = CachedSentimentDataset(train_records, tokenizer, max_length)
    dev_dataset = CachedSentimentDataset(dev_records, tokenizer, max_length)

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_sampler = build_weighted_sampler(train_records, oversample_power=cfg.minority_oversample_power)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=False,
        collate_fn=collate_batch,
        **loader_kwargs,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        **loader_kwargs,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": cfg.encoder_lr},
            {"params": model.sentiment_head.parameters(), "lr": cfg.head_lr},
            {"params": model.emotion_head.parameters(), "lr": cfg.head_lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    total_steps = (len(train_loader) * args.num_epochs) // cfg.gradient_accumulation_steps
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=not args.no_fp16 and device.type == "cuda")

    print(
        f"Training config: max_length={max_length}, batch_size={batch_size}, "
        f"grad_accum={cfg.gradient_accumulation_steps}, "
        f"num_workers={num_workers}, "
        f"encoder_lr={cfg.encoder_lr}, head_lr={cfg.head_lr}, "
        f"focal={'on' if cfg.use_focal_loss else 'off'}, "
        f"emotion_weight={cfg.emotion_loss_weight}, "
        f"oversample_power={cfg.minority_oversample_power}"
    )

    best_score = -1.0
    best_inference: dict[str, float] = {"neutral_penalty": 0.0, "emotion_temperature": 1.0}
    patience_counter = 0

    for epoch in range(args.num_epochs):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.num_epochs}")
        for step, batch in enumerate(progress, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            sentiment_labels = batch["sentiment_label"].to(device)
            emotion_targets = batch["emotion_target"].to(device)

            with torch.cuda.amp.autocast(enabled=not args.no_fp16 and device.type == "cuda"):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                losses = compute_loss(
                    outputs,
                    sentiment_labels,
                    emotion_targets,
                    sentiment_weight=cfg.sentiment_loss_weight,
                    emotion_weight=cfg.emotion_loss_weight,
                    emotion_kl_weight=cfg.emotion_kl_weight,
                    emotion_mse_weight=cfg.emotion_mse_weight,
                    class_weights=class_weights,
                    use_focal_loss=cfg.use_focal_loss,
                    focal_gamma=cfg.focal_gamma,
                )
                loss = losses["loss"] / cfg.gradient_accumulation_steps

            scaler.scale(loss).backward()
            if step % cfg.gradient_accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            running_loss += float(losses["loss"].detach().cpu())
            progress.set_postfix(loss=f"{running_loss / step:.4f}")

        metrics, inference_config = run_evaluation(model, dev_loader, device, cfg)
        print(json.dumps({"epoch": epoch + 1, **metrics, **inference_config}, ensure_ascii=False, indent=2))

        if metrics["score"] > best_score:
            best_score = metrics["score"]
            best_inference = inference_config
            patience_counter = 0
            save_checkpoint(model, tokenizer, output_dir, tag="best", inference_config=inference_config)
        else:
            patience_counter += 1
            if patience_counter > cfg.early_stopping_patience:
                print("Early stopping triggered.")
                break

    with open(output_dir / "best_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_score": best_score, **best_inference}, f, ensure_ascii=False, indent=2)
    print(f"Best checkpoint saved to: {output_dir / 'best'}")


def main() -> None:
    args = parse_args()
    train_one_task(args)


if __name__ == "__main__":
    main()
