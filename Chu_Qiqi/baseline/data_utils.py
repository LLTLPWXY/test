import json
import os
import random
from typing import Any

from config import (
    EMOTION_KEYS,
    FEWSHOT_N_PER_LABEL,
    SENTIMENT_LABELS,
)


def load_jsonl(path: str) -> list[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def format_example(item: dict, lang: str = "zh") -> str:
    sentiment = item["sentiment"]
    emotion = item["emotion"]
    emotion_str = json.dumps(emotion, ensure_ascii=False)
    return (
        f"文本: {item['text']}\n"
        f"输出: {{\"sentiment\": {{\"label\": \"{sentiment['label']}\", "
        f"\"point\": {sentiment['point']}}}, \"emotion\": {emotion_str}}}"
    )


def select_fewshot_examples(data: list[dict], n_per_label: int = FEWSHOT_N_PER_LABEL,
                            seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {label: [] for label in SENTIMENT_LABELS}
    for item in data:
        label = item["sentiment"]["label"]
        if label in by_label:
            by_label[label].append(item)

    selected: dict[str, list[dict]] = {}
    for label in SENTIMENT_LABELS:
        pool = by_label[label]
        if len(pool) <= n_per_label:
            selected[label] = pool[:]
        else:
            selected[label] = rng.sample(pool, n_per_label)
    return selected


def build_fewshot_text(examples: dict[str, list[dict]]) -> str:
    all_examples = []
    for label in SENTIMENT_LABELS:
        all_examples.extend(examples[label])
    rng = random.Random(42)
    rng.shuffle(all_examples)
    lines = []
    for item in all_examples:
        sentiment = item["sentiment"]
        emotion = item["emotion"]
        emotion_str = json.dumps(emotion, ensure_ascii=False)
        lines.append(
            f"文本: {item['text']}\n"
            f"输出: {{\"sentiment\": {{\"label\": \"{sentiment['label']}\", "
            f"\"point\": {sentiment['point']}}}, \"emotion\": {emotion_str}}}"
        )
    return "\n\n".join(lines)


def build_fewshot_crosslingual(training_lang_data: list[dict],
                                n_per_label: int = FEWSHOT_N_PER_LABEL) -> str:
    examples = select_fewshot_examples(training_lang_data, n_per_label)
    return build_fewshot_text(examples)


def build_labeled_pairs(zh_path: str, en_path: str) -> list[dict]:
    zh_data = load_jsonl(zh_path)
    en_data = load_jsonl(en_path)
    en_map = {d["id"]: d for d in en_data}
    pairs = []
    for zh_item in zh_data:
        en_item = en_map.get(zh_item["id"])
        if en_item:
            pairs.append({
                "id": zh_item["id"],
                "source_book": zh_item["source_book"],
                "zh": {
                    "text": zh_item["text"],
                    "sentiment": zh_item["sentiment"],
                    "emotion": zh_item["emotion"],
                },
                "en": {
                    "text": en_item["text"],
                    "sentiment": en_item["sentiment"],
                    "emotion": en_item["emotion"],
                },
            })
    return pairs
