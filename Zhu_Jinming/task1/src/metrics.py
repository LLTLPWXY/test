"""Evaluation metrics for Task1."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .config import (
    EMOTION_KEYS,
    EMOTION_KEYS_6,
    ID2SENTIMENT,
    OFFICIAL_SCORE_WEIGHTS,
    SENTIMENT_LABELS,
    SUBSCORE_WEIGHTS,
)


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def jensenshannon(p: np.ndarray, q: np.ndarray) -> float:
    """Square root of Jensen-Shannon divergence (same convention as scipy)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = np.sum(p * np.log((p + eps) / (m + eps)))
    kl_qm = np.sum(q * np.log((q + eps) / (m + eps)))
    return float(np.sqrt(max(0.0, 0.5 * (kl_pm + kl_qm))))


def accuracy_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def macro_f1_score(y_true, y_pred, labels: list) -> float:
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        f1s.append(f1)
    return float(np.mean(f1s))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_emos_sample(pred: np.ndarray, true: np.ndarray) -> float:
    """EMOS = (VSS + LMR + EDR) / 3, each in [0, 1]."""
    vss = max(0.0, cosine_similarity(pred, true))
    lmr = 1.0 if int(pred.argmax()) == int(true.argmax()) else 0.0
    js = jensenshannon(pred, true)
    if np.isnan(js):
        js = 1.0
    edr = max(0.0, 1.0 - js)
    return (vss + lmr + edr) / 3.0


def compute_emos(pred_emotions: np.ndarray, true_emotions: np.ndarray) -> float:
    scores = [
        compute_emos_sample(pred_emotions[i], true_emotions[i])
        for i in range(len(pred_emotions))
    ]
    return float(np.mean(scores))


def dominant_emotion(values: np.ndarray, keys: list[str]) -> list[int]:
    indices = [EMOTION_KEYS.index(k) for k in keys]
    sub = values[:, indices]
    return sub.argmax(axis=1).tolist()


def compute_emotion_macro_f1(
    pred_emotions: np.ndarray,
    true_emotions: np.ndarray,
    include_neutral: bool = False,
) -> float:
    keys = EMOTION_KEYS if include_neutral else EMOTION_KEYS_6
    pred_ids = dominant_emotion(pred_emotions, keys)
    true_ids = dominant_emotion(true_emotions, keys)
    label_ids = list(range(len(keys)))
    return macro_f1_score(true_ids, pred_ids, labels=label_ids)


def compute_metrics(
    sentiment_logits,
    sentiment_point_pred,
    emotion_pred,
    sentiment_labels,
    sentiment_point_true,
    emotion_true,
) -> dict[str, float]:
    sentiment_logits = _to_numpy(sentiment_logits)
    sentiment_point_pred = _to_numpy(sentiment_point_pred)
    emotion_pred = _to_numpy(emotion_pred)
    sentiment_labels = _to_numpy(sentiment_labels).astype(int)
    sentiment_point_true = _to_numpy(sentiment_point_true)
    emotion_true = _to_numpy(emotion_true)

    pred_labels = sentiment_logits.argmax(axis=1)
    true_label_names = [SENTIMENT_LABELS[i] for i in sentiment_labels]
    pred_label_names = [SENTIMENT_LABELS[i] for i in pred_labels]

    acc = accuracy_score(sentiment_labels, pred_labels)
    macro_f1 = macro_f1_score(
        true_label_names,
        pred_label_names,
        labels=SENTIMENT_LABELS,
    )
    emos = compute_emos(emotion_pred, emotion_true)
    f1_emo_6 = compute_emotion_macro_f1(emotion_pred, emotion_true, include_neutral=False)
    f1_emo_7 = compute_emotion_macro_f1(emotion_pred, emotion_true, include_neutral=True)
    mae_point = float(np.mean(np.abs(sentiment_point_pred - sentiment_point_true)))

    official_score = (
        OFFICIAL_SCORE_WEIGHTS["macro_f1"] * macro_f1
        + OFFICIAL_SCORE_WEIGHTS["emos"] * emos
        + OFFICIAL_SCORE_WEIGHTS["accuracy"] * acc
    )
    subscore1 = SUBSCORE_WEIGHTS["acc_pol"] * acc + SUBSCORE_WEIGHTS["f1_emo"] * f1_emo_6

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "emos": float(emos),
        "f1_emo_6": float(f1_emo_6),
        "f1_emo_7": float(f1_emo_7),
        "mae_point": mae_point,
        "official_score": float(official_score),
        "subscore1": float(subscore1),
    }


def format_metrics(metrics: dict[str, float]) -> str:
    lines = [
        f"Accuracy (Acc_pol): {metrics['accuracy']:.4f}",
        f"Macro-F1 (label): {metrics['macro_f1']:.4f}",
        f"EMOS: {metrics['emos']:.4f}",
        f"F1_emo (6-class): {metrics['f1_emo_6']:.4f}",
        f"F1_emo (7-class): {metrics['f1_emo_7']:.4f}",
        f"MAE (sentiment.point): {metrics['mae_point']:.4f}",
        f"Official Score: {metrics['official_score']:.4f}",
        f"SubScore1 (0.4*Acc + 0.6*F1_emo6): {metrics['subscore1']:.4f}",
    ]
    return "\n".join(lines)


def tune_sentiment_bias(
    sentiment_logits: np.ndarray,
    sentiment_labels: np.ndarray,
    sentiment_point_pred: np.ndarray | None = None,
    emotion_pred: np.ndarray | None = None,
    sentiment_point_true: np.ndarray | None = None,
    emotion_true: np.ndarray | None = None,
) -> list[float]:
    """Grid-search logit biases to maximize official score on dev."""
    sentiment_logits = _to_numpy(sentiment_logits)
    sentiment_labels = _to_numpy(sentiment_labels).astype(int)
    best_bias = [0.0, 0.0, 0.0]
    best_score = -1.0

    tune_full = (
        sentiment_point_pred is not None
        and emotion_pred is not None
        and sentiment_point_true is not None
        and emotion_true is not None
    )

    for b0 in np.arange(-0.3, 0.31, 0.1):
        for b1 in np.arange(-0.6, 0.11, 0.1):
            for b2 in np.arange(-0.3, 0.31, 0.1):
                bias = np.array([b0, b1, b2], dtype=float)
                if tune_full:
                    metrics = compute_metrics(
                        sentiment_logits + bias,
                        sentiment_point_pred,
                        emotion_pred,
                        sentiment_labels,
                        sentiment_point_true,
                        emotion_true,
                    )
                    score = metrics["official_score"]
                else:
                    pred = (sentiment_logits + bias).argmax(axis=1)
                    true_names = [SENTIMENT_LABELS[i] for i in sentiment_labels]
                    pred_names = [SENTIMENT_LABELS[i] for i in pred]
                    score = macro_f1_score(
                        true_names, pred_names, labels=SENTIMENT_LABELS
                    )
                if score > best_score:
                    best_score = score
                    best_bias = bias.tolist()
    return best_bias


def apply_sentiment_bias(
    sentiment_logits: np.ndarray,
    bias: list[float] | None,
) -> np.ndarray:
    if not bias:
        return _to_numpy(sentiment_logits)
    return _to_numpy(sentiment_logits) + np.asarray(bias, dtype=float)


def emotion_vector_to_dict(values: Iterable[float]) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = np.clip(arr, 0.0, None)
    total = arr.sum()
    if total <= 0:
        arr = np.ones(len(EMOTION_KEYS)) / len(EMOTION_KEYS)
    else:
        arr = arr / total
    return {key: round(float(v), 4) for key, v in zip(EMOTION_KEYS, arr)}


def logits_to_prediction(
    sentiment_logits: np.ndarray,
    sentiment_point: float,
    emotion_probs: np.ndarray,
    sentiment_bias: list[float] | None = None,
) -> dict:
    adjusted = apply_sentiment_bias(sentiment_logits, sentiment_bias)
    label_id = int(np.argmax(adjusted))
    return {
        "sentiment": {
            "label": ID2SENTIMENT[label_id],
            "point": round(float(sentiment_point), 2),
        },
        "emotion": emotion_vector_to_dict(emotion_probs),
    }
