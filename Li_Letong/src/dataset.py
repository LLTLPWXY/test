import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import EMOTION_KEYS, SENTIMENT2ID


def load_jsonl(path: Path | str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def emotion_dict_to_vector(emotion: dict) -> np.ndarray:
    return np.array([float(emotion[key]) for key in EMOTION_KEYS], dtype=np.float32)


def derive_sentiment_point(label: str, emotion_probs: np.ndarray) -> float:
    angry, disgusted, fearful, happy, sad, surprised, neutral = emotion_probs
    valence = happy + 0.3 * surprised - angry - disgusted - fearful - sad
    valence = float(np.clip(valence, -1.0, 1.0))
    if label == "positive":
        return float(np.clip(0.2 + 0.7 * max(valence, 0.0), 0.1, 0.9))
    if label == "negative":
        return float(np.clip(-0.2 + 0.7 * min(valence, 0.0), -0.8, -0.1))
    return float(np.clip(valence * 0.3, -0.2, 0.2))


def _encode_text(tokenizer, text: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    encoding = tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return encoding["input_ids"].squeeze(0), encoding["attention_mask"].squeeze(0)


class SentimentDataset(Dataset):
    """在线 tokenize（推理小数据集时使用）。"""

    def __init__(self, records: list[dict], tokenizer, max_length: int = 384):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        item = self.records[idx]
        input_ids, attention_mask = _encode_text(self.tokenizer, item["text"], self.max_length)
        sample = {"id": item["id"], "input_ids": input_ids, "attention_mask": attention_mask}
        if "sentiment" in item:
            sample["sentiment_label"] = SENTIMENT2ID[item["sentiment"]["label"]]
            sample["sentiment_point"] = float(item["sentiment"]["point"])
            sample["emotion_target"] = emotion_dict_to_vector(item["emotion"])
        return sample


class CachedSentimentDataset(Dataset):
    """训练前一次性 tokenize，避免每 epoch 重复编码。"""

    def __init__(self, records: list[dict], tokenizer, max_length: int = 384):
        self.samples: list[dict] = []
        for item in records:
            input_ids, attention_mask = _encode_text(tokenizer, item["text"], max_length)
            sample = {
                "id": item["id"],
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "sentiment" in item:
                sample["sentiment_label"] = SENTIMENT2ID[item["sentiment"]["label"]]
                sample["sentiment_point"] = float(item["sentiment"]["point"])
                sample["emotion_target"] = torch.from_numpy(emotion_dict_to_vector(item["emotion"]))
            self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


class PairDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int = 384):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        item = self.records[idx]
        zh_ids, zh_mask = _encode_text(self.tokenizer, item["zh"]["text"], self.max_length)
        en_ids, en_mask = _encode_text(self.tokenizer, item["en"]["text"], self.max_length)
        return {
            "id": item["id"],
            "zh_input_ids": zh_ids,
            "zh_attention_mask": zh_mask,
            "en_input_ids": en_ids,
            "en_attention_mask": en_mask,
        }


class CachedPairDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int = 384):
        self.samples: list[dict] = []
        for item in records:
            zh_ids, zh_mask = _encode_text(tokenizer, item["zh"]["text"], max_length)
            en_ids, en_mask = _encode_text(tokenizer, item["en"]["text"], max_length)
            self.samples.append(
                {
                    "id": item["id"],
                    "zh_input_ids": zh_ids,
                    "zh_attention_mask": zh_mask,
                    "en_input_ids": en_ids,
                    "en_attention_mask": en_mask,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def collate_batch(batch: list[dict]) -> dict:
    collated: dict = {}
    for key in batch[0].keys():
        if key == "id":
            collated[key] = [item[key] for item in batch]
        elif key == "emotion_target":
            if isinstance(batch[0][key], torch.Tensor):
                collated[key] = torch.stack([item[key] for item in batch])
            else:
                collated[key] = torch.from_numpy(np.stack([item[key] for item in batch])).float()
        elif key == "sentiment_label":
            collated[key] = torch.tensor([item[key] for item in batch], dtype=torch.long)
        elif key == "sentiment_point":
            collated[key] = torch.tensor([item[key] for item in batch], dtype=torch.float32)
        else:
            collated[key] = torch.stack([item[key] for item in batch])
    return collated
