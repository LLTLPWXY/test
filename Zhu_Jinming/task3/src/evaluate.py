"""Evaluate Task3 pair model on labeled dev pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import Task3Config
from .data import PairDataset, collate_pairs, merge_parallel_records
from .metrics import format_task3_metrics
from .train import evaluate_pairs


def load_pair_model_for_eval(checkpoint_dir: Path, device: torch.device):
    from .model import PairConsistencyModel

    with open(checkpoint_dir / "train_config.json", encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=False)
    model = PairConsistencyModel(
        meta.get("model_path", meta["model_name"]),
        zh_pooling="mean",
        en_pooling="mixed",
    )
    model.load_state_dict(
        torch.load(checkpoint_dir / "model.pt", map_location=device)
    )
    model.to(device)
    model.eval()
    return model, tokenizer, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    args = parser.parse_args()

    config = Task3Config()
    ckpt = Path(args.checkpoint_dir) if args.checkpoint_dir else config.checkpoint_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dev_zh, dev_en = config.dev_pairs_source()
    dev_records = merge_parallel_records(dev_zh, dev_en)

    model, tokenizer, meta = load_pair_model_for_eval(ckpt, device)
    config.fuse_predictions = meta.get("fuse_predictions", config.fuse_predictions)

    dev_ds = PairDataset(
        dev_records,
        tokenizer,
        tokenizer,
        meta.get("zh_max_length", config.zh_max_length()),
        meta.get("en_max_length", config.en_max_length()),
    )
    loader = DataLoader(
        dev_ds, batch_size=config.eval_batch_size, shuffle=False, collate_fn=collate_pairs
    )
    metrics = evaluate_pairs(model, loader, device, config)
    print("\n=== Task3 Dev Evaluation ===")
    print(format_task3_metrics(metrics))


if __name__ == "__main__":
    main()
