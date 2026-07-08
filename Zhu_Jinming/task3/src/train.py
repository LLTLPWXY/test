"""Training for Task3 pair consistency model."""

from __future__ import annotations

import argparse
import json
import random
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .config import Task3Config
from .data import PairDataset, collate_pairs, merge_parallel_records
from .metrics import compute_task3_score, format_task3_metrics
from .model import PairConsistencyModel, merge_task1_checkpoints, pair_total_loss
from .task1_bridge import load

_t1 = load()
ensure_local_model = _t1["ensure_local_model"]
SENTIMENT2ID = _t1["SENTIMENT2ID"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(records: list, side: str) -> torch.Tensor:
    key = f"{side}_sentiment_label"
    counts = [0, 0, 0]
    for item in records:
        if side == "zh":
            counts[SENTIMENT2ID[item["zh_sentiment_label"]]] += 1
        else:
            counts[SENTIMENT2ID[item["en_sentiment_label"]]] += 1
    total = sum(counts)
    return torch.tensor([total / (3 * max(c, 1)) for c in counts], dtype=torch.float)


@torch.no_grad()
def evaluate_pairs(model, loader, device, config: Task3Config) -> dict:
    model.eval()
    zh_logits_all, en_logits_all = [], []
    zh_emo_all, en_emo_all = [], []
    zh_true, en_true = [], []

    for batch in loader:
        zh_out, en_out = model(
            batch["zh_input_ids"].to(device),
            batch["zh_attention_mask"].to(device),
            batch["en_input_ids"].to(device),
            batch["en_attention_mask"].to(device),
        )
        zh_logits_all.append(zh_out["sentiment_logits"].cpu())
        en_logits_all.append(en_out["sentiment_logits"].cpu())
        zh_emo_all.append(zh_out["emotion_probs"].cpu())
        en_emo_all.append(en_out["emotion_probs"].cpu())
        zh_true.append(batch["zh_sentiment_label"])
        en_true.append(batch["en_sentiment_label"])

    zh_logits = torch.cat(zh_logits_all).numpy()
    en_logits = torch.cat(en_logits_all).numpy()
    zh_emo = torch.cat(zh_emo_all).numpy()
    en_emo = torch.cat(en_emo_all).numpy()
    zh_labels = torch.cat(zh_true).numpy()
    en_labels = torch.cat(en_true).numpy()

    if config.fuse_predictions:
        fused_logits = zh_logits + en_logits
        fused_emo = (zh_emo + en_emo) / 2.0
        fused_emo = fused_emo / fused_emo.sum(axis=1, keepdims=True).clip(min=1e-8)
        pred_zh = fused_logits.argmax(axis=1)
        pred_en = pred_zh.copy()
        zh_emo = fused_emo
        en_emo = fused_emo
    else:
        pred_zh = zh_logits.argmax(axis=1)
        pred_en = en_logits.argmax(axis=1)

    return compute_task3_score(
        pred_zh, pred_en, zh_emo, en_emo, zh_labels, en_labels
    )


def train(config: Task3Config) -> dict:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    if device.type == "cpu" and config.batch_size > 2:
        config.batch_size = 2
        config.eval_batch_size = min(config.eval_batch_size, 4)
        config.gradient_accumulation_steps = max(config.gradient_accumulation_steps, 4)

    config.checkpoint_dir().mkdir(parents=True, exist_ok=True)
    model_path = ensure_local_model(config.model_name)

    zh_path, en_path = config.train_pairs_source()
    dev_zh_path, dev_en_path = config.dev_pairs_source()
    train_records = merge_parallel_records(zh_path, en_path)
    dev_records = merge_parallel_records(dev_zh_path, dev_en_path)

    tokenizer = _t1["load_tokenizer"](config.model_name)

    train_ds = PairDataset(
        train_records,
        tokenizer,
        tokenizer,
        config.zh_max_length(),
        config.en_max_length(),
    )
    dev_ds = PairDataset(
        dev_records,
        tokenizer,
        tokenizer,
        config.zh_max_length(),
        config.en_max_length(),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_pairs,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_pairs,
    )

    model = PairConsistencyModel(
        model_path,
        zh_pooling=config.pooling,
        en_pooling="mixed",
    ).to(device)

    if config.init_from_task1:
        zh_ckpt, en_ckpt = config.task1_zh_checkpoint(), config.task1_en_checkpoint()
        if zh_ckpt.exists() and en_ckpt.exists():
            merge_task1_checkpoints(model, zh_ckpt, en_ckpt, device)
            print(f"Initialized from Task1 (averaged): {zh_ckpt.name} + {en_ckpt.name}")
        else:
            print("Task1 checkpoints not found; training from mDeBERTa only.")

    zh_weights = compute_class_weights(train_records, "zh").to(device)
    en_weights = compute_class_weights(train_records, "en").to(device)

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
    patience = 0
    history = []

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        running = 0.0
        optimizer.zero_grad()
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{config.num_epochs}")
        try:
            for step, batch in enumerate(progress, start=1):
                zh_out, en_out = model(
                    batch["zh_input_ids"].to(device),
                    batch["zh_attention_mask"].to(device),
                    batch["en_input_ids"].to(device),
                    batch["en_attention_mask"].to(device),
                )
                loss, details = pair_total_loss(
                    zh_out,
                    en_out,
                    {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()},
                    zh_weights,
                    en_weights,
                    config.loss_weights,
                )
                loss = loss / config.gradient_accumulation_steps
                loss.backward()
                running += details["total"]
                if step % config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                progress.set_postfix(loss=f"{details['total']:.4f}")
        except Exception:
            traceback.print_exc()
            raise

        dev_metrics = evaluate_pairs(model, dev_loader, device, config)
        dev_metrics["epoch"] = epoch
        dev_metrics["train_loss"] = running / len(train_loader)
        history.append(dev_metrics)
        print(f"\n[Task3] Dev after epoch {epoch}:")
        print(format_task3_metrics(dev_metrics))

        score = dev_metrics["official_score"]
        if score > best_score:
            best_score = score
            patience = 0
            save_dir = config.checkpoint_dir()
            torch.save(model.state_dict(), save_dir / "model.pt")
            tokenizer.save_pretrained(save_dir)
            with open(save_dir / "train_config.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model_name": config.model_name,
                        "model_path": model_path,
                        "zh_max_length": config.zh_max_length(),
                        "en_max_length": config.en_max_length(),
                        "fuse_predictions": config.fuse_predictions,
                        "best_score": best_score,
                        "metrics": dev_metrics,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"Saved best checkpoint to {save_dir}")
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                print("Early stopping.")
                break

    with open(config.output_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    return {"best_score": best_score, "history": history}


def parse_args() -> Task3Config:
    parser = argparse.ArgumentParser(description="Train Task3 pair model")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--skip_task1_init", action="store_true")
    parser.add_argument("--no_fuse", action="store_true")
    args = parser.parse_args()
    return Task3Config(
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        init_from_task1=not args.skip_task1_init,
        fuse_predictions=not args.no_fuse,
    )


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
