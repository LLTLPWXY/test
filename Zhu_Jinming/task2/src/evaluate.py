"""Evaluate Task2 checkpoint on source dev or zero-shot target dev."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import Task2Config
from .task1_bridge import load

_t1 = load()
MultiTaskSentimentModel = _t1["MultiTaskSentimentModel"]
SentimentDataset = _t1["SentimentDataset"]
apply_sentiment_bias = _t1["apply_sentiment_bias"]
compute_metrics = _t1["compute_metrics"]
format_metrics = _t1["format_metrics"]
evaluate_model = _t1["evaluate_model"]
read_jsonl = _t1["read_jsonl"]
collate_batch = _t1["collate_batch"]


def load_model(checkpoint_dir: Path, device: torch.device):
    with open(checkpoint_dir / "train_config.json", encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = MultiTaskSentimentModel(
        meta.get("model_path", meta["model_name"]),
        pooling=meta.get("pooling", "mean"),
    )
    model.load_state_dict(
        torch.load(checkpoint_dir / "model.pt", map_location=device)
    )
    model.to(device)
    model.eval()
    return model, tokenizer, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--direction", choices=["zh2en", "en2zh"], required=True
    )
    parser.add_argument(
        "--split",
        choices=["source_dev", "target_dev", "test"],
        default="target_dev",
        help="source_dev: train-lang validation; target_dev: zero-shot",
    )
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    args = parser.parse_args()

    config = Task2Config.for_direction(args.direction)
    checkpoint_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir
        else config.checkpoint_dir()
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_model(checkpoint_dir, device)

    if args.split == "source_dev":
        records = read_jsonl(config.dev_file())
        max_length = meta.get("train_max_length", config.train_max_length())
        label = f"source dev ({config.train_lang})"
    elif args.split == "target_dev":
        records = read_jsonl(config.target_dev_file())
        max_length = meta.get("test_max_length", config.test_max_length())
        label = f"zero-shot target dev ({config.test_lang})"
    else:
        records = read_jsonl(config.test_file())
        max_length = meta.get("test_max_length", config.test_max_length())
        print("Test split has no labels; use predict.py for submission.")
        return

    dataset = SentimentDataset(records, tokenizer, max_length, has_labels=True)
    loader = DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    metrics, raw = evaluate_model(model, loader, device, config)
    bias = meta.get("sentiment_bias")
    if bias:
        tuned = compute_metrics(
            apply_sentiment_bias(raw["sentiment_logits"], bias),
            raw["sentiment_points"],
            raw["emotion_probs"],
            raw["sentiment_labels"],
            raw["sentiment_point_true"],
            raw["emotion_true"],
        )
        print(f"\n=== {config.direction} | {label} ===")
        print(format_metrics(tuned))
    else:
        print(f"\n=== {config.direction} | {label} ===")
        print(format_metrics(metrics))


if __name__ == "__main__":
    main()
