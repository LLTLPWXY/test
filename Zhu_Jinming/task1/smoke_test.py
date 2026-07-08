#!/usr/bin/env python
"""Quick smoke test: verify one forward/backward step works on this machine."""

from __future__ import annotations

import sys
import traceback

import torch

from src.config import TrainConfig, ensure_local_model
from src.data import SentimentDataset, load_tokenizer, read_jsonl
from src.model import MultiTaskSentimentModel, multitask_loss
from src.train import collate_batch


def main() -> None:
    config = TrainConfig(lang="zh", batch_size=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    model_path = ensure_local_model(config.model_name)
    print(f"model: {model_path}")

    tokenizer = load_tokenizer(config.model_name)
    records = read_jsonl(config.train_file())[:2]
    ds = SentimentDataset(records, tokenizer, config.max_length)
    batch = collate_batch([ds[0]])

    print("loading model...", flush=True)
    model = MultiTaskSentimentModel(model_path).to(device)
    model.train()

    print("forward + backward...", flush=True)
    try:
        outputs = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
        )
        loss, details = multitask_loss(
            outputs,
            batch["sentiment_label"].to(device),
            batch["sentiment_point"].to(device),
            batch["emotion"].to(device),
        )
        loss.backward()
        print(f"OK  loss={details['total']:.4f}")
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
