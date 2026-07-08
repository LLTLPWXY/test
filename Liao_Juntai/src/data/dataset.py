"""
数据加载与预处理模块
- 加载 JSONL 格式数据
- Tokenization
- PyTorch Dataset / DataLoader
"""

import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


# 情感标签映射
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

# 7 维情绪键名（固定顺序）
EMOTION_KEYS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]


def load_jsonl(file_path: str) -> List[Dict]:
    """加载 JSONL 文件，每行一个 JSON 对象"""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(file_path: str, data: List[Dict]) -> None:
    """保存为 JSONL 文件"""
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


class SentimentDataset(Dataset):
    """
    情感分析数据集

    支持三种数据格式:
    1. 单语数据（task1/task2）: {id, text, sentiment: {label, point}, emotion: {...}}
    2. 配对数据（task3）: {id, zh: {text}, en: {text}}
    """

    def __init__(
        self,
        data: List[Dict],
        tokenizer,
        max_length: int = 256,
        lang: str = "zh",  # "zh" or "en"
        has_labels: bool = True,
        is_paired: bool = False,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.lang = lang
        self.has_labels = has_labels
        self.is_paired = is_paired

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        if self.is_paired:
            # Task 3 配对数据
            text = item[self.lang]["text"]
        else:
            text = item["text"]

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        result = {
            "id": item["id"],
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }

        if self.has_labels and not self.is_paired:
            # 单语标签
            sentiment = item["sentiment"]
            emotion = item["emotion"]

            result["sentiment_label"] = torch.tensor(
                LABEL2ID[sentiment["label"]], dtype=torch.long
            )
            result["sentiment_point"] = torch.tensor(
                sentiment["point"], dtype=torch.float
            )
            # 7 维情绪概率向量
            result["emotion"] = torch.tensor(
                [emotion[k] for k in EMOTION_KEYS], dtype=torch.float
            )

        elif self.has_labels and self.is_paired:
            # 配对数据中某语言的标签（若存在）
            if "sentiment" in item[self.lang]:
                sentiment = item[self.lang]["sentiment"]
                emotion = item[self.lang]["emotion"]
                result["sentiment_label"] = torch.tensor(
                    LABEL2ID[sentiment["label"]], dtype=torch.long
                )
                result["sentiment_point"] = torch.tensor(
                    sentiment["point"], dtype=torch.float
                )
                result["emotion"] = torch.tensor(
                    [emotion[k] for k in EMOTION_KEYS], dtype=torch.float
                )

        return result


@dataclass
class DataConfig:
    """数据配置"""
    train_zh_path: str = ""
    train_en_path: str = ""
    dev_zh_path: str = ""
    dev_en_path: str = ""
    test_zh_path: str = ""
    test_en_path: str = ""
    test_pairs_path: str = ""
    max_length: int = 256
    batch_size: int = 16
    num_workers: int = 0


def create_dataloader(
    dataset: SentimentDataset,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """创建 DataLoader"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


def load_all_data(data_dir: str) -> Dict[str, List[Dict]]:
    """加载所有数据文件"""
    import os

    files = {
        "train_zh": os.path.join(data_dir, "task1", "zh_train.jsonl"),
        "train_en": os.path.join(data_dir, "task1", "en_train.jsonl"),
        "dev_zh": os.path.join(data_dir, "task1", "zh_dev.jsonl"),
        "dev_en": os.path.join(data_dir, "task1", "en_dev.jsonl"),
        "test_zh": os.path.join(data_dir, "task1", "zh_test_public.jsonl"),
        "test_en": os.path.join(data_dir, "task1", "en_test_public.jsonl"),
        "test_pairs": os.path.join(data_dir, "task3", "test_pairs_public.jsonl"),
    }

    data = {}
    for name, path in files.items():
        if os.path.exists(path):
            data[name] = load_jsonl(path)
        else:
            print(f"警告: 文件不存在 {path}")

    return data


def combine_multilingual_data(
    zh_data: List[Dict],
    en_data: List[Dict],
) -> List[Dict]:
    """
    合并中英文数据用于联合训练
    为每条数据添加 lang 标记
    """
    combined = []
    for item in zh_data:
        combined.append({**item, "_lang": "zh"})
    for item in en_data:
        combined.append({**item, "_lang": "en"})
    return combined


class MultilingualSentimentDataset(Dataset):
    """
    多语言联合训练 Dataset
    将中英文数据混合，统一 tokenize
    """

    def __init__(
        self,
        zh_data: List[Dict],
        en_data: List[Dict],
        tokenizer,
        max_length: int = 256,
        has_labels: bool = True,
    ):
        self.data = []
        # 中文数据
        for item in zh_data:
            self.data.append({"item": item, "lang": "zh"})
        # 英文数据
        for item in en_data:
            self.data.append({"item": item, "lang": "en"})

        self.tokenizer = tokenizer
        self.max_length = max_length
        self.has_labels = has_labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        entry = self.data[idx]
        item = entry["item"]
        text = item["text"]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        result = {
            "id": item["id"],
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "lang": 0 if entry["lang"] == "zh" else 1,  # 0=zh, 1=en
        }

        if self.has_labels:
            sentiment = item["sentiment"]
            emotion = item["emotion"]
            result["sentiment_label"] = torch.tensor(
                LABEL2ID[sentiment["label"]], dtype=torch.long
            )
            result["sentiment_point"] = torch.tensor(
                sentiment["point"], dtype=torch.float
            )
            result["emotion"] = torch.tensor(
                [emotion[k] for k in EMOTION_KEYS], dtype=torch.float
            )

        return result


def analyze_dataset(data: List[Dict], name: str = "") -> Dict:
    """分析数据集基本统计信息"""
    from collections import Counter

    labels = [d["sentiment"]["label"] for d in data]
    points = [d["sentiment"]["point"] for d in data]
    dominant_emotions = Counter()
    for d in data:
        max_e = max(d["emotion"], key=d["emotion"].get)
        dominant_emotions[max_e] += 1

    stats = {
        "name": name,
        "count": len(data),
        "label_dist": dict(Counter(labels)),
        "point_range": (min(points), max(points)),
        "point_mean": sum(points) / len(points),
        "dominant_emotion_dist": dict(dominant_emotions.most_common()),
        "source_books": sorted(set(d.get("source_book", "?") for d in data)),
    }
    return stats
