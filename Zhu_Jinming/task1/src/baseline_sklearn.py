"""Lightweight TF-IDF baseline when pretrained models are unavailable offline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import FeatureUnion, Pipeline

from .config import EMOTION_KEYS, ID2SENTIMENT, SENTIMENT2ID, TrainConfig
from .data import read_jsonl
from .metrics import compute_metrics, format_metrics


def build_baseline_pipeline(lang: str) -> Pipeline:
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        max_features=80000,
        sublinear_tf=True,
    )
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=40000,
        sublinear_tf=True,
    )
    features = FeatureUnion([("char", char_vec), ("word", word_vec)])

    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    C=2.0,
                    random_state=42,
                ),
            ),
        ]
    )


def train_baseline(config: TrainConfig) -> dict:
    train_records = read_jsonl(config.train_file())
    dev_records = read_jsonl(config.dev_file())

    texts = [r["text"] for r in train_records]
    y_sent = [SENTIMENT2ID[r["sentiment"]["label"]] for r in train_records]
    y_point = np.array([r["sentiment"]["point"] for r in train_records], dtype=float)
    y_emo = np.array(
        [[r["emotion"][k] for k in EMOTION_KEYS] for r in train_records],
        dtype=float,
    )

    sent_model = build_baseline_pipeline(config.lang)
    sent_model.fit(texts, y_sent)

    point_model = Pipeline(
        [
            ("features", sent_model.named_steps["features"]),
            ("reg", Ridge(alpha=1.0)),
        ]
    )
    point_model.fit(texts, y_point)

    emo_model = Pipeline(
        [
            ("features", sent_model.named_steps["features"]),
            (
                "reg",
                MultiOutputRegressor(Ridge(alpha=1.0), n_jobs=-1),
            ),
        ]
    )
    emo_model.fit(texts, y_emo)

    dev_texts = [r["text"] for r in dev_records]
    sent_logits = sent_model.predict_proba(dev_texts)
    # Align proba columns to label ids
    aligned_logits = np.zeros((len(dev_texts), 3), dtype=float)
    for col_idx, class_id in enumerate(sent_model.named_steps["clf"].classes_):
        aligned_logits[:, class_id] = sent_logits[:, col_idx]

    point_pred = point_model.predict(dev_texts)
    emo_pred = emo_model.predict(dev_texts)
    emo_pred = np.clip(emo_pred, 0.0, None)
    emo_pred = emo_pred / emo_pred.sum(axis=1, keepdims=True)

    metrics = compute_metrics(
        aligned_logits,
        point_pred,
        emo_pred,
        [SENTIMENT2ID[r["sentiment"]["label"]] for r in dev_records],
        [r["sentiment"]["point"] for r in dev_records],
        [[r["emotion"][k] for k in EMOTION_KEYS] for r in dev_records],
    )

    save_dir = config.output_dir / f"{config.lang}_baseline"
    save_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"sentiment": sent_model, "point": point_model, "emotion": emo_model},
        save_dir / "baseline.joblib",
    )
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(format_metrics(metrics))
    return metrics


def predict_baseline(config: TrainConfig, output_path: Path) -> None:
    bundle = joblib.load(config.output_dir / f"{config.lang}_baseline" / "baseline.joblib")
    records = read_jsonl(config.test_file())
    texts = [r["text"] for r in records]

    sent_model = bundle["sentiment"]
    point_model = bundle["point"]
    emo_model = bundle["emotion"]

    sent_proba = sent_model.predict_proba(texts)
    aligned_logits = np.zeros((len(texts), 3), dtype=float)
    for col_idx, class_id in enumerate(sent_model.named_steps["clf"].classes_):
        aligned_logits[:, class_id] = sent_proba[:, col_idx]

    points = point_model.predict(texts)
    emo = emo_model.predict(texts)
    emo = np.clip(emo, 0.0, None)
    emo = emo / emo.sum(axis=1, keepdims=True)

    from .metrics import logits_to_prediction

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec, logit, point, emo_vec in zip(records, aligned_logits, points, emo):
            pred = logits_to_prediction(logit, point, emo_vec)
            f.write(json.dumps({"id": rec["id"], **pred}, ensure_ascii=False) + "\n")

    print(f"Baseline predictions saved to {output_path}")
