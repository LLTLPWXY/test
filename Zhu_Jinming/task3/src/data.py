"""Parallel pair data loading for Task3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .task1_bridge import load

_t1 = load()
SENTIMENT2ID = _t1["SENTIMENT2ID"]
EMOTION_KEYS = _t1["EMOTION_KEYS"]


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def read_test_pairs(path: Path | str) -> list[dict[str, Any]]:
    return read_jsonl(path)


def merge_parallel_records(
    zh_path: Path, en_path: Path
) -> list[dict[str, Any]]:
    zh_map = {r["id"]: r for r in read_jsonl(zh_path)}
    en_map = {r["id"]: r for r in read_jsonl(en_path)}
    common = sorted(set(zh_map) & set(en_map))
    pairs = []
    for pid in common:
        zh, en = zh_map[pid], en_map[pid]
        pairs.append(
            {
                "id": pid,
                "source_book": zh.get("source_book", en.get("source_book")),
                "zh_text": zh["text"],
                "en_text": en["text"],
                "zh_sentiment_label": zh["sentiment"]["label"],
                "en_sentiment_label": en["sentiment"]["label"],
                "zh_sentiment_point": float(zh["sentiment"]["point"]),
                "en_sentiment_point": float(en["sentiment"]["point"]),
                "zh_emotion": [float(zh["emotion"][k]) for k in EMOTION_KEYS],
                "en_emotion": [float(en["emotion"][k]) for k in EMOTION_KEYS],
            }
        )
    return pairs


def normalize_emotion(values: list[float]) -> list[float]:
    total = sum(values)
    if total <= 0:
        n = len(values)
        return [1.0 / n] * n
    return [v / total for v in values]


class PairDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        zh_tokenizer,
        en_tokenizer,
        zh_max_length: int,
        en_max_length: int,
        has_labels: bool = True,
    ) -> None:
        self.records = records
        self.zh_tokenizer = zh_tokenizer
        self.en_tokenizer = en_tokenizer
        self.zh_max_length = zh_max_length
        self.en_max_length = en_max_length
        self.has_labels = has_labels

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, tokenizer, text: str, max_length: int) -> dict:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.records[idx]
        zh = self._encode(self.zh_tokenizer, item["zh_text"], self.zh_max_length)
        en = self._encode(self.en_tokenizer, item["en_text"], self.en_max_length)
        sample = {
            "id": item["id"],
            "zh_input_ids": zh["input_ids"],
            "zh_attention_mask": zh["attention_mask"],
            "en_input_ids": en["input_ids"],
            "en_attention_mask": en["attention_mask"],
        }
        if self.has_labels:
            sample["zh_sentiment_label"] = torch.tensor(
                SENTIMENT2ID[item["zh_sentiment_label"]], dtype=torch.long
            )
            sample["en_sentiment_label"] = torch.tensor(
                SENTIMENT2ID[item["en_sentiment_label"]], dtype=torch.long
            )
            sample["zh_sentiment_point"] = torch.tensor(
                item["zh_sentiment_point"], dtype=torch.float
            )
            sample["en_sentiment_point"] = torch.tensor(
                item["en_sentiment_point"], dtype=torch.float
            )
            sample["zh_emotion"] = torch.tensor(
                normalize_emotion(item["zh_emotion"]), dtype=torch.float
            )
            sample["en_emotion"] = torch.tensor(
                normalize_emotion(item["en_emotion"]), dtype=torch.float
            )
        return sample


class TestPairDataset(Dataset):
    """Test pairs from task3 jsonl (zh/en text only)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        zh_tokenizer,
        en_tokenizer,
        zh_max_length: int,
        en_max_length: int,
    ) -> None:
        self.records = records
        self.zh_tokenizer = zh_tokenizer
        self.en_tokenizer = en_tokenizer
        self.zh_max_length = zh_max_length
        self.en_max_length = en_max_length

    def __len__(self) -> int:
        return len(self.records)

    def _encode(self, tokenizer, text: str, max_length: int) -> dict:
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.records[idx]
        zh = self._encode(self.zh_tokenizer, item["zh"]["text"], self.zh_max_length)
        en = self._encode(self.en_tokenizer, item["en"]["text"], self.en_max_length)
        return {
            "id": item["id"],
            "zh_input_ids": zh["input_ids"],
            "zh_attention_mask": zh["attention_mask"],
            "en_input_ids": en["input_ids"],
            "en_attention_mask": en["attention_mask"],
        }


def collate_pairs(batch: list[dict]) -> dict:
    out: dict[str, Any] = {"id": [b["id"] for b in batch]}
    for key in batch[0]:
        if key == "id":
            continue
        out[key] = torch.stack([b[key] for b in batch])
    return out
