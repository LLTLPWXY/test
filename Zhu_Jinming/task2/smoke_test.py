#!/usr/bin/env python
"""Quick smoke test for Task2 imports and one forward pass."""

from __future__ import annotations

import sys
import traceback

import torch

from src.config import Task2Config
from src.task1_bridge import load

_t1 = load()
MultiTaskSentimentModel = _t1["MultiTaskSentimentModel"]
SentimentDataset = _t1["SentimentDataset"]
collate_batch = _t1["collate_batch"]
ensure_local_model = _t1["ensure_local_model"]
load_tokenizer = _t1["load_tokenizer"]
multitask_loss = _t1["multitask_loss"]
read_jsonl = _t1["read_jsonl"]


def main() -> None:
    config = Task2Config.for_direction("zh2en", batch_size=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}, direction: {config.direction}")

    model_path = ensure_local_model(config.model_name)
    tokenizer = load_tokenizer(config.model_name)
    records = read_jsonl(config.train_file())[:2]
    batch = collate_batch([SentimentDataset(records, tokenizer, config.train_max_length())[0]])

    model = MultiTaskSentimentModel(model_path, pooling=config.pooling).to(device)
    model.train()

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
            loss_weights=config.loss_weights,
            focal_gamma=config.focal_gamma,
            emotion_cosine_weight=config.emotion_cosine_weight,
        )
        loss.backward()
        print(f"OK  loss={details['total']:.4f}")
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
