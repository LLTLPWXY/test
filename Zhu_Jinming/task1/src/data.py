"""Data loading utilities for Task1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

from .config import EMOTION_KEYS, SENTIMENT2ID, ensure_local_model, resolve_model_path


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def emotion_dict_to_vector(emotion: dict[str, float]) -> list[float]:
    return [float(emotion[key]) for key in EMOTION_KEYS]


def normalize_emotion_vector(values: list[float]) -> list[float]:
    total = sum(values)
    if total <= 0:
        n = len(values)
        return [1.0 / n] * n
    return [v / total for v in values]


class SentimentDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer,
        max_length: int = 256,
        has_labels: bool = True,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.has_labels = has_labels

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.records[idx]
        encoded = self.tokenizer(
            item["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        sample = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "id": item["id"],
        }
        if self.has_labels:
            sample["sentiment_label"] = torch.tensor(
                SENTIMENT2ID[item["sentiment"]["label"]], dtype=torch.long
            )
            sample["sentiment_point"] = torch.tensor(
                float(item["sentiment"]["point"]), dtype=torch.float
            )
            emotion_vec = normalize_emotion_vector(
                emotion_dict_to_vector(item["emotion"])
            )
            sample["emotion"] = torch.tensor(emotion_vec, dtype=torch.float)
        return sample


def _require_tokenizer_deps(model_name: str) -> None:
    """mDeBERTa tokenizer needs sentencepiece + protobuf."""
    if "deberta" not in model_name.lower():
        return

    import importlib.util

    missing = []
    if importlib.util.find_spec("sentencepiece") is None:
        missing.append("sentencepiece")
    if importlib.util.find_spec("google.protobuf") is None:
        missing.append("protobuf")

    if missing:
        pkgs = " ".join(missing)
        raise ImportError(
            f"模型 {model_name} 的 tokenizer 需要: {pkgs}\n"
            f"请运行: pip install {pkgs}\n"
            "安装后重新执行训练命令。"
        )


def load_tokenizer(model_name: str):
    """Load tokenizer from local project models/ only (fully offline)."""
    model_path = ensure_local_model(model_name)
    _require_tokenizer_deps(model_name)

    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # Slow tokenizer avoids byte-fallback issues with mDeBERTa on some servers.
    return AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, use_fast=False
    )


def compute_sentiment_class_weights(records: list[dict[str, Any]]) -> torch.Tensor:
    counts = [0, 0, 0]
    for item in records:
        counts[SENTIMENT2ID[item["sentiment"]["label"]]] += 1
    total = sum(counts)
    weights = [total / (3 * max(c, 1)) for c in counts]
    return torch.tensor(weights, dtype=torch.float)


def make_weighted_sampler(records: list[dict[str, Any]]) -> WeightedRandomSampler:
    """Oversample minority sentiment classes (positive / negative)."""
    counts = [0, 0, 0]
    for item in records:
        counts[SENTIMENT2ID[item["sentiment"]["label"]]] += 1
    class_weight = {idx: 1.0 / max(count, 1) for idx, count in enumerate(counts)}
    sample_weights = [
        class_weight[SENTIMENT2ID[item["sentiment"]["label"]]] for item in records
    ]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
