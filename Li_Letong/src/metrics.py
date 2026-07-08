import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import accuracy_score, f1_score

from .config import EMOTION_KEYS, ID2SENTIMENT
from .dataset import derive_sentiment_point, emotion_dict_to_vector


def _to_label_name(label) -> str:
    if isinstance(label, str):
        return label
    return ID2SENTIMENT[int(label)]


def compute_emos(pred_emotions: np.ndarray, true_emotions: np.ndarray) -> float:
    """EMOS = (VSS + LMR + EDR) / 3, each in [0, 1]."""
    if pred_emotions.ndim == 1:
        pred_emotions = pred_emotions[None, :]
        true_emotions = true_emotions[None, :]

    vss_scores = []
    lmr_scores = []
    edr_scores = []
    for pred, true in zip(pred_emotions, true_emotions):
        pred = np.clip(pred, 1e-8, 1.0)
        true = np.clip(true, 1e-8, 1.0)
        pred = pred / pred.sum()
        true = true / true.sum()

        cosine = float(np.dot(pred, true) / (np.linalg.norm(pred) * np.linalg.norm(true) + 1e-8))
        vss_scores.append(max(0.0, cosine))

        lmr_scores.append(1.0 if int(pred.argmax()) == int(true.argmax()) else 0.0)

        js = float(jensenshannon(pred, true))
        edr_scores.append(max(0.0, 1.0 - js))

    return float(np.mean([np.mean(vss_scores), np.mean(lmr_scores), np.mean(edr_scores)]))


def evaluate_task12(
    pred_labels: list[str],
    true_labels: list[str],
    pred_emotions: np.ndarray,
    true_emotions: np.ndarray,
) -> dict[str, float]:
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", labels=["positive", "negative", "neutral"])
    acc = accuracy_score(true_labels, pred_labels)
    emos = compute_emos(pred_emotions, true_emotions)
    score = macro_f1 * 0.5 + emos * 0.3 + acc * 0.2
    return {
        "macro_f1": float(macro_f1),
        "accuracy": float(acc),
        "emos": float(emos),
        "score": float(score),
    }


def evaluate_task3(
    pred_labels_zh: list[str],
    pred_labels_en: list[str],
    pred_emotions_zh: np.ndarray,
    pred_emotions_en: np.ndarray,
    true_labels_zh: list[str] | None = None,
    true_labels_en: list[str] | None = None,
) -> dict[str, float]:
    n = len(pred_labels_zh)
    label_consistency = sum(z == e for z, e in zip(pred_labels_zh, pred_labels_en)) / n
    emos_cross = compute_emos(pred_emotions_zh, pred_emotions_en)

    if true_labels_zh is not None and true_labels_en is not None:
        anchor = 0
        for pz, pe, tz, te in zip(pred_labels_zh, pred_labels_en, true_labels_zh, true_labels_en):
            if pz == pe and (pz == tz or pe == te):
                anchor += 1
        correctness_anchor = anchor / n
    else:
        correctness_anchor = 0.0

    score = label_consistency * 0.4 + emos_cross * 0.3 + correctness_anchor * 0.3
    return {
        "label_consistency": float(label_consistency),
        "emos_cross": float(emos_cross),
        "correctness_anchor": float(correctness_anchor),
        "score": float(score),
    }


def format_emotion_dict(probs: np.ndarray) -> dict[str, float]:
    """7 维 emotion：固定键序、2 位小数、总和为 1（符合提交模板）。"""
    probs = normalize_emotion_probs(np.asarray(probs, dtype=np.float64).reshape(-1))
    values = [round(float(p), 2) for p in probs[:-1]]
    values.append(round(1.0 - sum(values), 2))
    if values[-1] < 0:
        values = [round(float(p), 2) for p in probs]
        diff = round(1.0 - sum(values), 2)
        idx = int(np.argmax(values))
        values[idx] = round(values[idx] + diff, 2)
    return {key: values[i] for i, key in enumerate(EMOTION_KEYS)}


def format_sentiment_point(point: float) -> float:
    """sentiment.point：[-1, 1]、2 位小数。"""
    point = round(float(np.clip(point, -1.0, 1.0)), 2)
    return 0.0 if point == 0.0 else point


def predictions_to_submission_row(
    sample_id: int,
    sentiment_label: str,
    emotion_probs: np.ndarray,
) -> dict:
    label = sentiment_label.lower()
    if label not in {"positive", "neutral", "negative"}:
        raise ValueError(f"invalid sentiment label: {sentiment_label}")
    point = format_sentiment_point(derive_sentiment_point(label, emotion_probs))
    return {
        "id": int(sample_id),
        "sentiment": {"label": label, "point": point},
        "emotion": format_emotion_dict(emotion_probs),
    }


def predictions_to_task3_side(sentiment_label: str, emotion_probs: np.ndarray) -> dict:
    label = sentiment_label.lower()
    return {
        "sentiment": {"label": label},
        "emotion": format_emotion_dict(emotion_probs),
    }


def predictions_to_task3_row(
    sample_id: int,
    label_zh: str,
    emotion_zh: np.ndarray,
    label_en: str,
    emotion_en: np.ndarray,
) -> dict:
    return {
        "id": int(sample_id),
        "zh": predictions_to_task3_side(label_zh, emotion_zh),
        "en": predictions_to_task3_side(label_en, emotion_en),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ": ")) + "\n")


def normalize_emotion_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.clip(probs, 1e-8, None)
    return probs / probs.sum(axis=-1, keepdims=True)
