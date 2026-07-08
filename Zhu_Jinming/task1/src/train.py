"""Training script for Task1 monolingual sentiment model."""
#cd C:/-BCCL-CSA-2026--main/task1
#python run_all.py
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from .config import TrainConfig, ensure_local_model
from .data import (
    SentimentDataset,
    compute_sentiment_class_weights,
    load_tokenizer,
    make_weighted_sampler,
    read_jsonl,
)
from .metrics import (
    apply_sentiment_bias,
    compute_metrics,
    format_metrics,
    tune_sentiment_bias,
)
from .model import MultiTaskSentimentModel, multitask_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_batch(batch: list[dict]) -> dict:
    keys = batch[0].keys()
    out = {}
    for key in keys:
        if key == "id":
            out[key] = [item[key] for item in batch]
        else:
            out[key] = torch.stack([item[key] for item in batch])
    return out


@torch.no_grad()
def evaluate_model(model, dataloader, device, config: TrainConfig):
    model.eval()
    all_logits, all_points, all_emotions = [], [], []
    all_labels, all_true_points, all_true_emotions = [], [], []
    total_loss = 0.0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids, attention_mask)

        sentiment_label = batch["sentiment_label"].to(device)
        sentiment_point = batch["sentiment_point"].to(device)
        emotion = batch["emotion"].to(device)

        loss, _ = multitask_loss(
            outputs,
            sentiment_label,
            sentiment_point,
            emotion,
            class_weights=None,
            loss_weights=config.loss_weights,
            focal_gamma=config.focal_gamma,
            label_smoothing=config.label_smoothing,
            emotion_cosine_weight=config.emotion_cosine_weight,
        )
        total_loss += loss.item()

        all_logits.append(outputs["sentiment_logits"].cpu())
        all_points.append(outputs["sentiment_point"].cpu())
        all_emotions.append(outputs["emotion_probs"].cpu())
        all_labels.append(sentiment_label.cpu())
        all_true_points.append(sentiment_point.cpu())
        all_true_emotions.append(emotion.cpu())

    metrics = compute_metrics(
        torch.cat(all_logits),
        torch.cat(all_points),
        torch.cat(all_emotions),
        torch.cat(all_labels),
        torch.cat(all_true_points),
        torch.cat(all_true_emotions),
    )
    metrics["loss"] = total_loss / max(len(dataloader), 1)
    raw = {
        "sentiment_logits": torch.cat(all_logits),
        "sentiment_labels": torch.cat(all_labels),
        "sentiment_points": torch.cat(all_points),
        "emotion_probs": torch.cat(all_emotions),
        "sentiment_point_true": torch.cat(all_true_points),
        "emotion_true": torch.cat(all_true_emotions),
    }
    return metrics, raw


def train(config: TrainConfig) -> dict:
    import traceback

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    # CPU / low-memory servers: smaller batch avoids silent OOM kills on Windows.
    if device.type == "cpu" and config.batch_size > 2:
        print(
            f"CPU detected: reducing batch_size {config.batch_size} -> 2 "
            f"(use --batch_size to override)",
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
    max_length = config.effective_max_length()

    train_ds = SentimentDataset(train_records, tokenizer, max_length)
    dev_ds = SentimentDataset(dev_records, tokenizer, max_length)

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
    class_weights = (
        compute_sentiment_class_weights(train_records).to(device)
        if config.use_class_weights
        else None
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.encoder.parameters(),
                "lr": config.learning_rate,
            },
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
        len(train_loader)
        * config.num_epochs
        // config.gradient_accumulation_steps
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
        f"Preset [{config.lang}]: max_length={max_length}, pooling={config.pooling}, "
        f"focal_gamma={config.focal_gamma}, sampler={config.use_weighted_sampler}, "
        f"label_smooth={config.label_smoothing}",
        flush=True,
    )

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{config.num_epochs}")
        try:
            for step, batch in enumerate(progress, start=1):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids, attention_mask)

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
        tuned_metrics = compute_metrics(
            apply_sentiment_bias(dev_raw["sentiment_logits"], sentiment_bias),
            dev_raw["sentiment_points"],
            dev_raw["emotion_probs"],
            dev_raw["sentiment_labels"],
            dev_raw["sentiment_point_true"],
            dev_raw["emotion_true"],
        )
        dev_metrics["tuned_official_score"] = tuned_metrics["official_score"]
        dev_metrics["tuned_macro_f1"] = tuned_metrics["macro_f1"]
        history.append(dev_metrics)

        print(f"\n[{config.lang.upper()}] Dev metrics after epoch {epoch}:")
        print(format_metrics(dev_metrics))
        print(
            f"Tuned Official Score: {tuned_metrics['official_score']:.4f} "
            f"(bias={sentiment_bias})"
        )

        score = tuned_metrics["official_score"]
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
                        "lang": config.lang,
                        "model_name": config.model_name,
                        "model_path": model_path,
                        "max_length": max_length,
                        "pooling": config.pooling,
                        "sentiment_bias": best_sentiment_bias,
                        "best_score": best_score,
                        "metrics": {**dev_metrics, **tuned_metrics},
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

    summary_path = config.output_dir / f"{config.lang}_train_history.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    return {"best_score": best_score, "history": history}


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train Task1 sentiment model")
    parser.add_argument("--lang", choices=["zh", "en"], default="zh")
    parser.add_argument("--model_name", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    overrides = {
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "learning_rate": args.learning_rate,
        "num_epochs": args.num_epochs,
        "seed": args.seed,
    }
    if args.max_length is not None:
        overrides["max_length"] = args.max_length
    config = TrainConfig.for_lang(
        lang=args.lang,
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
