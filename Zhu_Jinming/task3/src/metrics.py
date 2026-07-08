"""Task3 metrics per 评分细则 §6."""

from __future__ import annotations

import numpy as np

from .config import TASK3_SCORE_WEIGHTS
from .task1_bridge import load

_t1 = load()
SENTIMENT_LABELS = _t1["SENTIMENT_LABELS"]
SENTIMENT2ID = _t1["SENTIMENT2ID"]
ID2SENTIMENT = {v: k for k, v in SENTIMENT2ID.items()}
EMOTION_KEYS = _t1["EMOTION_KEYS"]


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def jensenshannon(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = np.sum(p * np.log((p + eps) / (m + eps)))
    kl_qm = np.sum(q * np.log((q + eps) / (m + eps)))
    return float(np.sqrt(max(0.0, 0.5 * (kl_pm + kl_qm))))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_emos_sample(pred: np.ndarray, ref: np.ndarray) -> float:
    vss = max(0.0, cosine_similarity(pred, ref))
    lmr = 1.0 if int(pred.argmax()) == int(ref.argmax()) else 0.0
    js = jensenshannon(pred, ref)
    edr = max(0.0, 1.0 - js)
    return (vss + lmr + edr) / 3.0


def compute_emos_cross(
    pred_zh: np.ndarray, pred_en: np.ndarray
) -> float:
    scores = [
        compute_emos_sample(pred_zh[i], pred_en[i])
        for i in range(len(pred_zh))
    ]
    return float(np.mean(scores))


def compute_label_consistency(
    pred_labels_zh: np.ndarray, pred_labels_en: np.ndarray
) -> float:
    return float(np.mean(pred_labels_zh == pred_labels_en))


def compute_correctness_anchor(
    pred_labels_zh: np.ndarray,
    pred_labels_en: np.ndarray,
    true_labels_zh: np.ndarray,
    true_labels_en: np.ndarray,
) -> float:
    consistent = pred_labels_zh == pred_labels_en
    zh_ok = pred_labels_zh == true_labels_zh
    en_ok = pred_labels_en == true_labels_en
    anchor = consistent & (zh_ok | en_ok)
    return float(np.mean(anchor))


def compute_task3_score(
    pred_labels_zh,
    pred_labels_en,
    pred_emotions_zh,
    pred_emotions_en,
    true_labels_zh,
    true_labels_en,
) -> dict[str, float]:
    pred_labels_zh = _to_numpy(pred_labels_zh).astype(int)
    pred_labels_en = _to_numpy(pred_labels_en).astype(int)
    true_labels_zh = _to_numpy(true_labels_zh).astype(int)
    true_labels_en = _to_numpy(true_labels_en).astype(int)
    pred_emotions_zh = _to_numpy(pred_emotions_zh)
    pred_emotions_en = _to_numpy(pred_emotions_en)

    label_consistency = compute_label_consistency(pred_labels_zh, pred_labels_en)
    emos_cross = compute_emos_cross(pred_emotions_zh, pred_emotions_en)
    correctness_anchor = compute_correctness_anchor(
        pred_labels_zh,
        pred_labels_en,
        true_labels_zh,
        true_labels_en,
    )
    official_score = (
        TASK3_SCORE_WEIGHTS["label_consistency"] * label_consistency
        + TASK3_SCORE_WEIGHTS["emos_cross"] * emos_cross
        + TASK3_SCORE_WEIGHTS["correctness_anchor"] * correctness_anchor
    )
    return {
        "label_consistency": label_consistency,
        "emos_cross": emos_cross,
        "correctness_anchor": correctness_anchor,
        "official_score": float(official_score),
    }


def format_task3_metrics(metrics: dict[str, float]) -> str:
    return "\n".join(
        [
            f"LabelConsistency: {metrics['label_consistency']:.4f}",
            f"EMOS_cross: {metrics['emos_cross']:.4f}",
            f"CorrectnessAnchor: {metrics['correctness_anchor']:.4f}",
            f"Score_Pair: {metrics['official_score']:.4f}",
        ]
    )
