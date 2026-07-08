import json
import os
import random
from collections import defaultdict

from .book_knowledge import BOOK_KNOWLEDGE, Genre

from config import FEWSHOT_N_PER_LABEL, SENTIMENT_LABELS


class StratifiedFewShot:
    def __init__(self, train_data: list[dict]):
        self.book_index: dict[str, dict[str, list[dict]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for item in train_data:
            book = item.get("source_book", "unknown")
            label = item["sentiment"]["label"]
            if label in SENTIMENT_LABELS:
                self.book_index[book][label].append(item)

    def select(
        self,
        n_per_label: int = FEWSHOT_N_PER_LABEL,
        target_book: str | None = None,
        seed: int = 42,
    ) -> dict[str, list[dict]]:
        rng = random.Random(seed)
        selected: dict[str, list[dict]] = {label: [] for label in SENTIMENT_LABELS}

        if target_book and target_book in self.book_index:
            target_genre = BOOK_KNOWLEDGE.get(target_book, None)
            if target_genre:
                target_genre = target_genre.genre
            same_genre_books = [
                b for b in self.book_index
                if BOOK_KNOWLEDGE.get(b) and BOOK_KNOWLEDGE[b].genre == target_genre and b != target_book
            ]
            other_books = [
                b for b in self.book_index
                if b != target_book and b not in same_genre_books
            ]
        else:
            target_book = None
            same_genre_books = []
            other_books = []

        for label in SENTIMENT_LABELS:
            pool: list[dict] = []
            remaining = n_per_label

            if target_book:
                same_book = self.book_index[target_book].get(label, [])
                n_same = min(len(same_book), max(1, n_per_label // 2))
                pool.extend(rng.sample(same_book, n_same) if len(same_book) >= n_same else same_book)
                remaining -= len(pool)

            if remaining > 0 and target_book and same_genre_books:
                genre_pool = []
                for b in same_genre_books:
                    genre_pool.extend(self.book_index[b].get(label, []))
                if genre_pool:
                    n_genre = min(len(genre_pool), remaining)
                    pool.extend(rng.sample(genre_pool, n_genre))
                    remaining = n_per_label - len(pool)

            if remaining > 0:
                if target_book:
                    candidate_books = other_books
                else:
                    candidate_books = list(self.book_index.keys())

                cross_pool = []
                for b in candidate_books:
                    cross_pool.extend(self.book_index[b].get(label, []))
                if cross_pool:
                    n_cross = min(len(cross_pool), remaining)
                    pool.extend(rng.sample(cross_pool, n_cross))
                    remaining = n_per_label - len(pool)

            if remaining > 0:
                all_pool = []
                for b in self.book_index:
                    all_pool.extend(self.book_index[b].get(label, []))
                already = {id(ex) for ex in pool}
                extra = [ex for ex in all_pool if id(ex) not in already]
                if extra:
                    pool.extend(rng.sample(extra, min(len(extra), remaining)))

            rng.shuffle(pool)
            selected[label] = pool[:n_per_label]

        return selected

    def select_diverse(self, n_per_label: int = FEWSHOT_N_PER_LABEL,
                       seed: int = 42) -> dict[str, list[dict]]:
        """Maximize book diversity: each label's N examples from N different books."""
        rng = random.Random(seed)
        selected: dict[str, list[dict]] = {label: [] for label in SENTIMENT_LABELS}

        for label in SENTIMENT_LABELS:
            book_entries = {
                b: items
                for b, label_dict in self.book_index.items()
                if (items := label_dict.get(label, []))
            }
            diverse_books = list(book_entries.keys())
            rng.shuffle(diverse_books)
            for b in diverse_books:
                if len(selected[label]) >= n_per_label:
                    break
                items = book_entries[b]
                selected[label].append(rng.choice(items))
            rng.shuffle(selected[label])

        return selected


def format_fewshot_text(examples: dict[str, list[dict]]) -> str:
    """Format selected few-shot examples into prompt text."""
    all_examples = []
    for label in SENTIMENT_LABELS:
        all_examples.extend(examples.get(label, []))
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


def format_pair_fewshot_text(zh_examples: dict[str, list[dict]],
                              en_examples: dict[str, list[dict]]) -> str:
    """Format few-shot for Task3 pair predictions."""
    rng = random.Random(42)
    all_pairs = []
    for label in SENTIMENT_LABELS:
        zh_items = zh_examples.get(label, [])
        en_items = en_examples.get(label, [])
        for i in range(min(len(zh_items), len(en_items))):
            all_pairs.append({"zh": zh_items[i], "en": en_items[i]})

    rng.shuffle(all_pairs)
    lines = []
    for pair in all_pairs:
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


def build_fewshot_library(train_data: list[dict], output_path: str) -> None:
    """Pre-build few-shot library indexed by source_book."""
    selector = StratifiedFewShot(train_data)
    library = {}
    all_books = sorted(selector.book_index.keys())
    for book in all_books:
        library[book] = {}
        for strategy in ["same_book", "diverse"]:
            if strategy == "same_book" and book in selector.book_index:
                library[book][strategy] = selector.select(target_book=book)
            elif strategy == "diverse":
                library[book][strategy] = selector.select_diverse()
    library["_diverse"] = selector.select_diverse()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(_serialize_library(library), f, ensure_ascii=False, indent=2)


def load_fewshot_library(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _serialize_library(library: dict) -> dict:
    return library
