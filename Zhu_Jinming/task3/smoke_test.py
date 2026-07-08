#!/usr/bin/env python
"""Smoke test for Task3 pair model."""

from __future__ import annotations

import torch

from src.config import Task3Config
from src.data import PairDataset, collate_pairs, merge_parallel_records
from src.model import PairConsistencyModel, pair_total_loss
from src.task1_bridge import load

_t1 = load()


def main() -> None:
    config = Task3Config(batch_size=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = _t1["ensure_local_model"](config.model_name)
    tokenizer = _t1["load_tokenizer"](config.model_name)

    zh_path, en_path = config.train_pairs_source()
    records = merge_parallel_records(zh_path, en_path)[:2]
    batch = collate_pairs([PairDataset(records, tokenizer, tokenizer, 128, 128)[0]])

    model = PairConsistencyModel(model_path).to(device)
    model.train()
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
        None,
        None,
        config.loss_weights,
    )
    loss.backward()
    print(f"OK  loss={details['total']:.4f}")


if __name__ == "__main__":
    main()
