"""Training for Task2 cross-lingual zero-shot transfer."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .config import Task2Config
from .task1_bridge import load

_t1 = load()
MultiTaskSentimentModel = _t1["MultiTaskSentimentModel"]
SentimentDataset = _t1["SentimentDataset"]
apply_sentiment_bias = _t1["apply_sentiment_bias"]
collate_batch = _t1["collate_batch"]
compute_metrics = _t1["compute_metrics"]
compute_sentiment_class_weights = _t1["compute_sentiment_class_weights"]
ensure_local_model = _t1["ensure_local_model"]
evaluate_model = _t1["evaluate_model"]
format_metrics = _t1["format_metrics"]
load_tokenizer = _t1["load_tokenizer"]
make_weighted_sampler = _t1["make_weighted_sampler"]
multitask_loss = _t1["multitask_loss"]
read_jsonl = _t1["read_jsonl"]
set_seed = _t1["set_seed"]
tune_sentiment_bias = _t1["tune_sentiment_bias"]


def load_init_weights(
    model: MultiTaskSentimentModel,
    checkpoint_dir: Path,
    device: torch.device,
) -> None:
    """Warm-start from Task1 (or prior) checkpoint."""
    ckpt_path = checkpoint_dir / "model.pt"
    if not ckpt_path.exists():
        print(f"Warning: init checkpoint not found: {ckpt_path}", flush=True)
        return
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    print(f"Loaded init weights from {checkpoint_dir}", flush=True)


@torch.no_grad()
def evaluate_zero_shot(
    model,
    records: list,
    tokenizer,
    max_length: int,
    device: torch.device,
    config: Task2Config,
    sentiment_bias: list[float] | None = None,
) -> dict:
    """Evaluate on target-language dev (zero-shot diagnostic)."""
    if not records or "sentiment" not in records[0]:
        return {}

    dataset = SentimentDataset(records, tokenizer, max_length, has_labels=True)
    loader = DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )
    metrics, raw = evaluate_model(model, loader, device, config)
    if sentiment_bias:
        tuned = compute_metrics(
            apply_sentiment_bias(raw["sentiment_logits"], sentiment_bias),
            raw["sentiment_points"],
            raw["emotion_probs"],
            raw["sentiment_labels"],
            raw["sentiment_point_true"],
            raw["emotion_true"],
        )
        metrics["tuned_official_score"] = tuned["official_score"]
    return metrics


def train(config: Task2Config) -> dict:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    print(
        f"Direction: {config.direction} "
        f"(train={config.train_lang}, test={config.test_lang})",
        flush=True,
    )

    if device.type == "cpu" and config.batch_size > 2:
        print(
            f"CPU detected: reducing batch_size {config.batch_size} -> 2",
            flush=True,
        )
        config.batch_size = 2
        config.eval_batch_size = min(config.eval_batch_size, 4)
        if config.gradient_accumulation_steps < 4:
            config.gradient_accumulation_steps = 4

    config.checkpoint_dir().mkdir(parents=True, exist_ok=True)
    model_path = ensure_local_model(config.model_name)
    print(f"Model path (local): {model_path}", flush=True)

    tokenizer = load_tokenizer(config.model_name)
    train_records = read_jsonl(config.train_file())
    dev_records = read_jsonl(config.dev_file())
    target_dev_records = (
        read_jsonl(config.target_dev_file()) if config.eval_target_dev else []
    )
    train_max_len = config.train_max_length()

    train_ds = SentimentDataset(train_records, tokenizer, train_max_len)
    dev_ds = SentimentDataset(dev_records, tokenizer, train_max_len)

    sampler = (
        make_weighted_sampler(train_records) if config.use_weighted_sampler else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        collate_fn=collate_batch,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    model = MultiTaskSentimentModel(model_path, pooling=config.pooling).to(device)
    if config.init_checkpoint:
        load_init_weights(model, Path(config.init_checkpoint), device)

    class_weights = (
        compute_sentiment_class_weights(train_records).to(device)
        if config.use_class_weights
        else None
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": config.learning_rate},
            {
                "params": [
                    *model.sentiment_head.parameters(),
                    *model.point_head.parameters(),
                    *model.emotion_head.parameters(),
                ],
                "lr": config.head_learning_rate,
            },
        ],
        weight_decay=config.weight_decay,
    )
    total_steps = (
        len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * config.warmup_ratio),
        num_training_steps=total_steps,
    )

    best_score = -1.0
    patience_counter = 0
    history = []
    best_sentiment_bias = [0.0, 0.0, 0.0]

    print(
        f"train_max_length={train_max_len}, test_max_length={config.test_max_length()}, "
        f"pooling={config.pooling}, init={config.init_checkpoint}",
        flush=True,
    )

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{config.num_epochs}")

        try:
            for step, batch in enumerate(progress, start=1):
                outputs = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                )
                loss, details = multitask_loss(
                    outputs,
                    batch["sentiment_label"].to(device),
                    batch["sentiment_point"].to(device),
                    batch["emotion"].to(device),
                    class_weights=class_weights,
                    loss_weights=config.loss_weights,
                    focal_gamma=config.focal_gamma,
                    label_smoothing=config.label_smoothing,
                    emotion_cosine_weight=config.emotion_cosine_weight,
                )
                loss = loss / config.gradient_accumulation_steps
                loss.backward()
                running_loss += details["total"]

                if step % config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                progress.set_postfix(loss=f"{details['total']:.4f}")
        except Exception:
            print("\nTraining failed:", flush=True)
            traceback.print_exc()
            raise

        dev_metrics, dev_raw = evaluate_model(model, dev_loader, device, config)
        dev_metrics["epoch"] = epoch
        dev_metrics["train_loss"] = running_loss / len(train_loader)

        sentiment_bias = tune_sentiment_bias(
            dev_raw["sentiment_logits"],
            dev_raw["sentiment_labels"],
            dev_raw.get("sentiment_points"),
            dev_raw.get("emotion_probs"),
            dev_raw.get("sentiment_point_true"),
            dev_raw.get("emotion_true"),
        )
        tuned_src = compute_metrics(
            apply_sentiment_bias(dev_raw["sentiment_logits"], sentiment_bias),
            dev_raw["sentiment_points"],
            dev_raw["emotion_probs"],
            dev_raw["sentiment_labels"],
            dev_raw["sentiment_point_true"],
            dev_raw["emotion_true"],
        )
        dev_metrics["tuned_official_score"] = tuned_src["official_score"]

        if target_dev_records:
            zs_metrics = evaluate_zero_shot(
                model,
                target_dev_records,
                tokenizer,
                config.test_max_length(),
                device,
                config,
                sentiment_bias=sentiment_bias,
            )
            if zs_metrics:
                dev_metrics["zero_shot_official_score"] = zs_metrics.get(
                    "tuned_official_score", zs_metrics["official_score"]
                )
                dev_metrics["zero_shot_macro_f1"] = zs_metrics["macro_f1"]

        history.append(dev_metrics)

        print(f"\n[{config.direction.upper()}] Source dev (epoch {epoch}):")
        print(format_metrics(dev_metrics))
        print(f"Tuned Official Score (source): {tuned_src['official_score']:.4f}")
        if "zero_shot_official_score" in dev_metrics:
            print(
                f"Zero-shot on {config.test_lang} dev: "
                f"{dev_metrics['zero_shot_official_score']:.4f} "
                f"(Macro-F1={dev_metrics.get('zero_shot_macro_f1', 0):.4f})"
            )

        score = tuned_src["official_score"]
        if score > best_score:
            best_score = score
            patience_counter = 0
            best_sentiment_bias = sentiment_bias
            save_dir = config.checkpoint_dir()
            torch.save(model.state_dict(), save_dir / "model.pt")
            tokenizer.save_pretrained(save_dir)
            with open(save_dir / "train_config.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "direction": config.direction,
                        "train_lang": config.train_lang,
                        "test_lang": config.test_lang,
                        "model_name": config.model_name,
                        "model_path": model_path,
                        "train_max_length": train_max_len,
                        "test_max_length": config.test_max_length(),
                        "pooling": config.pooling,
                        "sentiment_bias": best_sentiment_bias,
                        "init_checkpoint": str(config.init_checkpoint)
                        if config.init_checkpoint
                        else None,
                        "best_score": best_score,
                        "metrics": {**dev_metrics, **tuned_src},
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"Saved best checkpoint to {save_dir}")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                print("Early stopping triggered.")
                break

    summary_path = config.output_dir / f"{config.direction}_train_history.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    return {"best_score": best_score, "history": history}


def parse_args() -> Task2Config:
    parser = argparse.ArgumentParser(
        description="Train Task2 zero-shot transfer model"
    )
    parser.add_argument(
        "--direction",
        choices=["zh2en", "en2zh"],
        default="zh2en",
        help="zh2en: train zh, test en; en2zh: train en, test zh",
    )
    parser.add_argument("--model_name", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--init_checkpoint",
        type=str,
        default=None,
        help="Warm-start from checkpoint (default: task1/{train_lang}_best)",
    )
    parser.add_argument(
        "--no_init",
        action="store_true",
        help="Train from scratch without Task1 warm-start",
    )
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    overrides = {
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
    }
    if args.num_epochs is not None:
        overrides["num_epochs"] = args.num_epochs
    if args.no_init:
        overrides["init_checkpoint"] = None
    elif args.init_checkpoint:
        overrides["init_checkpoint"] = Path(args.init_checkpoint)

    config = Task2Config.for_direction(
        args.direction,
        model_name=args.model_name,
        **overrides,
    )
    if args.output_dir:
        config.output_dir = Path(args.output_dir)
    return config


def main() -> None:
    config = parse_args()
    train(config)


if __name__ == "__main__":
    main()
