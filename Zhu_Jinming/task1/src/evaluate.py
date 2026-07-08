"""Evaluate a trained Task1 checkpoint on dev/test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import TrainConfig
from .data import SentimentDataset, read_jsonl
from .metrics import compute_metrics, format_metrics
from .model import MultiTaskSentimentModel
from .train import collate_batch, evaluate_model


def load_model(checkpoint_dir: Path, device: torch.device) -> tuple:
    with open(checkpoint_dir / "train_config.json", encoding="utf-8") as f:
        meta = json.load(f)

    model_name = meta.get("model_path", meta["model_name"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = MultiTaskSentimentModel(
        model_name,
        pooling=meta.get("pooling", "mean"),
    )
    model.load_state_dict(torch.load(checkpoint_dir / "model.pt", map_location=device))
    model.to(device)
    model.eval()
    return model, tokenizer, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["zh", "en"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    args = parser.parse_args()

    config = TrainConfig.for_lang(args.lang)
    checkpoint_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir
        else config.checkpoint_dir()
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_model(checkpoint_dir, device)

    if args.split == "dev":
        records = read_jsonl(config.dev_file())
        has_labels = True
    else:
        records = read_jsonl(config.test_file())
        has_labels = False

    dataset = SentimentDataset(
        records, tokenizer, meta.get("max_length", config.max_length), has_labels=has_labels
    )
    loader = DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    if has_labels:
        metrics, _ = evaluate_model(model, loader, device, config)
        print(format_metrics(metrics))
    else:
        print("Test split has no labels; use predict.py to generate submissions.")


if __name__ == "__main__":
    main()
