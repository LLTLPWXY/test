"""Dev-set tuning and inference-time decoding for sentiment / emotion heads."""

from __future__ import annotations

import numpy as np

from .config import ID2SENTIMENT, SENTIMENT2ID, TrainConfig
from .metrics import evaluate_task12, normalize_emotion_probs


def decode_sentiment_labels(
    sentiment_logits: np.ndarray,
    neutral_penalty: float = 0.0,
    neutral_id: int | None = None,
) -> tuple[list[str], np.ndarray]:
    neutral_id = SENTIMENT2ID["neutral"] if neutral_id is None else neutral_id
    adjusted = sentiment_logits.copy()
    if neutral_penalty > 0:
        adjusted[:, neutral_id] -= neutral_penalty
    pred_ids = adjusted.argmax(axis=-1)
    labels = [ID2SENTIMENT[int(i)] for i in pred_ids]
    return labels, pred_ids


def decode_emotion_probs(emotion_logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    temp = max(float(temperature), 1e-6)
    scaled = emotion_logits / temp
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return normalize_emotion_probs(exp)


def tune_inference_params(
    sentiment_logits: np.ndarray,
    emotion_logits: np.ndarray,
    true_labels: list[str],
    true_emotions: np.ndarray,
    cfg: TrainConfig | None = None,
) -> dict[str, float]:
    cfg = cfg or TrainConfig()
    best_score = -1.0
    best_params = {"neutral_penalty": 0.0, "emotion_temperature": 1.0}

    for penalty in cfg.neutral_penalty_candidates:
        pred_labels, _ = decode_sentiment_labels(sentiment_logits, neutral_penalty=penalty)
        for temp in cfg.emotion_temperature_candidates:
            pred_emotions = decode_emotion_probs(emotion_logits, temperature=temp)
            metrics = evaluate_task12(pred_labels, true_labels, pred_emotions, true_emotions)
            if metrics["score"] > best_score:
                best_score = metrics["score"]
                best_params = {
                    "neutral_penalty": float(penalty),
                    "emotion_temperature": float(temp),
                    "dev_score": float(metrics["score"]),
                    "dev_macro_f1": float(metrics["macro_f1"]),
                    "dev_emos": float(metrics["emos"]),
                }

    return best_params
