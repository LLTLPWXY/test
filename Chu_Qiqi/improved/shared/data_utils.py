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


_LABEL_TO_EXPECTED_EMOTION = {
    "positive": "happy",
    "negative": ["sad", "angry", "fearful"],
    "neutral": "neutral",
}


def _is_emotion_aligned(item: dict) -> bool:
    label = item["sentiment"]["label"]
    dominant = max(item["emotion"], key=item["emotion"].get)
    expected = _LABEL_TO_EXPECTED_EMOTION[label]
    if isinstance(expected, list):
        return dominant in expected
    return dominant == expected


def select_fewshot_emotion_aligned(data: list[dict],
                                   n_per_label: int = FEWSHOT_N_PER_LABEL,
                                   seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {label: [] for label in SENTIMENT_LABELS}
    for item in data:
        label = item["sentiment"]["label"]
        if label in by_label and _is_emotion_aligned(item):
            by_label[label].append(item)

    selected: dict[str, list[dict]] = {}
    for label in SENTIMENT_LABELS:
        pool = by_label[label]
        if len(pool) <= n_per_label:
            selected[label] = pool[:]
        else:
            selected[label] = rng.sample(pool, n_per_label)
    return selected


def select_fewshot_book_diverse(data: list[dict],
                                n_per_label: int = FEWSHOT_N_PER_LABEL,
                                seed: int = 42,
                                min_books: int = 8) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    aligned = [item for item in data if _is_emotion_aligned(item)]

    by_label: dict[str, list[dict]] = {label: [] for label in SENTIMENT_LABELS}
    for item in aligned:
        label = item["sentiment"]["label"]
        if label in by_label:
            by_label[label].append(item)

    selected: dict[str, list[dict]] = {}
    used_books: set[str] = set()

    def _pick_diverse(pool, n, used):
        by_book: dict[str, list[dict]] = {}
        for item in pool:
            by_book.setdefault(item["source_book"], []).append(item)
        books = list(by_book.keys())
        rng.shuffle(books)

        picked = []
        remaining = []
        for book in books:
            if len(picked) >= n:
                remaining.extend(by_book[book])
                continue
            candidates = [it for it in by_book[book] if it["source_book"] not in used]
            if candidates:
                pick = rng.choice(candidates)
                picked.append(pick)
                used.add(pick["source_book"])
            else:
                remaining.extend(by_book[book])

        if len(picked) < n:
            need = n - len(picked)
            rng.shuffle(remaining)
            picked.extend(remaining[:need])

        return picked[:n]

    for label in SENTIMENT_LABELS:
        pool = by_label[label]
        if len(pool) <= n_per_label:
            selected[label] = pool[:]
            for item in pool:
                used_books.add(item["source_book"])
        else:
            selected[label] = _pick_diverse(pool, n_per_label, used_books)

    return selected


def select_fewshot_label_stratified(data: list[dict],
                                    n_per_label: int = FEWSHOT_N_PER_LABEL,
                                    seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)

    by_label: dict[str, list[dict]] = {label: [] for label in SENTIMENT_LABELS}
    for item in data:
        label = item["sentiment"]["label"]
        if label in by_label:
            by_label[label].append(item)

    selected: dict[str, list[dict]] = {}
    used_books: set[str] = set()

    def _pick_diverse(pool, n, used):
        by_book: dict[str, list[dict]] = {}
        for item in pool:
            by_book.setdefault(item["source_book"], []).append(item)
        books = list(by_book.keys())
        rng.shuffle(books)

        picked = []
        remaining = []
        for book in books:
            if len(picked) >= n:
                remaining.extend(by_book[book])
                continue
            candidates = [it for it in by_book[book] if it["source_book"] not in used]
            if candidates:
                pick = rng.choice(candidates)
                picked.append(pick)
                used.add(pick["source_book"])
            else:
                remaining.extend(by_book[book])

        if len(picked) < n:
            need = n - len(picked)
            rng.shuffle(remaining)
            picked.extend(remaining[:need])

        return picked[:n]

    for label in SENTIMENT_LABELS:
        pool = by_label[label]
        if len(pool) <= n_per_label:
            selected[label] = pool[:]
            for item in pool:
                used_books.add(item["source_book"])
        else:
            selected[label] = _pick_diverse(pool, n_per_label, used_books)

    return selected


def select_fewshot_for_book(data: list[dict], target_book: str,
                            n_per_label: int = 3, seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    book_data = [item for item in data if item["source_book"] == target_book]

    if len(book_data) < n_per_label * len(SENTIMENT_LABELS):
        return select_fewshot_book_diverse(data, n_per_label=n_per_label, seed=seed)

    by_label: dict[str, list[dict]] = {label: [] for label in SENTIMENT_LABELS}
    for item in book_data:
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


def select_fewshot_contrastive(data: list[dict],
                               n_per_label: int = 4,
                               n_hard: int = 1,
                               seed: int = 42) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    aligned = [item for item in data if _is_emotion_aligned(item)]

    by_label: dict[str, list[dict]] = {label: [] for label in SENTIMENT_LABELS}
    for item in aligned:
        label = item["sentiment"]["label"]
        if label in by_label:
            by_label[label].append(item)

    selected: dict[str, list[dict]] = {}
    used_books: set[str] = set()

    def _pick_diverse(pool, n, used):
        by_book: dict[str, list[dict]] = {}
        for item in pool:
            by_book.setdefault(item["source_book"], []).append(item)
        books = list(by_book.keys())
        rng.shuffle(books)

        picked = []
        remaining = []
        for book in books:
            if len(picked) >= n:
                remaining.extend(by_book[book])
                continue
            candidates = [it for it in by_book[book] if it["source_book"] not in used]
            if candidates:
                pick = rng.choice(candidates)
                picked.append(pick)
                used.add(pick["source_book"])
            else:
                remaining.extend(by_book[book])

        if len(picked) < n:
            need = n - len(picked)
            rng.shuffle(remaining)
            picked.extend(remaining[:need])

        return picked[:n]

    for label in SENTIMENT_LABELS:
        pool = by_label[label]
        if len(pool) <= n_per_label:
            selected[label] = pool[:]
            for item in pool:
                used_books.add(item["source_book"])
        else:
            selected[label] = _pick_diverse(pool, n_per_label, used_books)

    if n_hard > 0:
        neutral_pool = by_label.get("neutral", [])
        hard_negatives = sorted(
            neutral_pool,
            key=lambda item: item["emotion"].get("neutral", 0)
        )[:n_hard]
        selected.setdefault("hard_negatives", []).extend(hard_negatives)

    return selected


def build_fewshot_contrastive(examples: dict[str, list[dict]]) -> str:
    all_examples = []
    for label in ["positive", "neutral", "negative"]:
        all_examples.extend(examples.get(label, []))
    hard_negatives = examples.get("hard_negatives", [])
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

    for item in hard_negatives:
        sentiment = item["sentiment"]
        emotion = item["emotion"]
        emotion_str = json.dumps(emotion, ensure_ascii=False)
        lines.append(
            f"文本: {item['text']}\n"
            f"输出: {{\"sentiment\": {{\"label\": \"{sentiment['label']}\", "
            f"\"point\": {sentiment['point']}}}, \"emotion\": {emotion_str}}}"
        )

    return "\n\n".join(lines)


def build_real_pairs_fewshot(zh_train: list[dict], en_train: list[dict],
                             n_consistent: int = 5,
                             n_inconsistent: int = 2,
                             seed: int = 42) -> str:
    rng = random.Random(seed)
    zh_map = {d["id"]: d for d in zh_train}
    en_map = {d["id"]: d for d in en_train}
    common_ids = sorted(set(zh_map.keys()) & set(en_map.keys()))

    consistent_pairs = []
    inconsistent_pairs = []
    for _id in common_ids:
        zl = zh_map[_id]["sentiment"]["label"]
        el = en_map[_id]["sentiment"]["label"]
        pair = {
            "id": _id,
            "zh": zh_map[_id],
            "en": en_map[_id],
        }
        if zl == el:
            consistent_pairs.append(pair)
        else:
            inconsistent_pairs.append(pair)

    rng.shuffle(consistent_pairs)
    rng.shuffle(inconsistent_pairs)

    selected = consistent_pairs[:n_consistent] + inconsistent_pairs[:n_inconsistent]
    rng.shuffle(selected)

    lines = []
    for pair in selected:
        zh_em = json.dumps(pair["zh"]["emotion"], ensure_ascii=False)
        en_em = json.dumps(pair["en"]["emotion"], ensure_ascii=False)
        lines.append(
            f"中文: {pair['zh']['text']}\n"
            f"英文: {pair['en']['text']}\n"
            f"输出: {{\"zh\": {{\"sentiment\": {{\"label\": \"{pair['zh']['sentiment']['label']}\"}}, "
            f"\"emotion\": {zh_em}}}, "
            f"\"en\": {{\"sentiment\": {{\"label\": \"{pair['en']['sentiment']['label']}\"}}, "
            f"\"emotion\": {en_em}}}}}"
        )
    return "\n\n".join(lines)
