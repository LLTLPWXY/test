"""T3-specific postprocessing: Label Reconciliation + Emotion Soft Alignment."""

import json

EMOTION_KEYS = ["angry", "disgusted", "fearful", "happy", "sad", "surprised", "neutral"]

POSITIVE_EMOTIONS = {"happy"}
NEGATIVE_EMOTIONS = {"angry", "sad", "fearful", "disgusted"}


def _dominant_emotion(emotion: dict[str, float]) -> str:
    return max(EMOTION_KEYS, key=lambda k: emotion.get(k, 0))


def _emotion_to_label(dominant: str) -> str:
    if dominant in POSITIVE_EMOTIONS:
        return "positive"
    if dominant in NEGATIVE_EMOTIONS:
        return "negative"
    return "neutral"


def reconcile(predictions: list[dict]) -> dict[str, int]:
    """Fix label disagreement when dominant emotion agrees.
    
    For each pair with zh.label ≠ en.label:
      - Same dominant emotion → unify labels to match that emotion
      - Different dominant emotions → high-emotion-concentration side wins
        (if |max_zh - max_en| > 0.15)
    
    Returns: {"changed": int, "pairs_fixed": int}
    """
    changed = 0
    pairs_fixed = 0
    for p in predictions:
        zh = p["zh"]
        en = p["en"]
        zh_label = zh["sentiment"]["label"]
        en_label = en["sentiment"]["label"]
        if zh_label == en_label:
            continue

        zh_dom = _dominant_emotion(zh["emotion"])
        en_dom = _dominant_emotion(en["emotion"])

        if zh_dom == en_dom:
            target = _emotion_to_label(zh_dom)
            if zh_label != target:
                zh["sentiment"]["label"] = target
                changed += 1
            if en_label != target:
                en["sentiment"]["label"] = target
                changed += 1
            pairs_fixed += 1
        else:
            zh_conf = zh["emotion"].get(zh_dom, 0)
            en_conf = en["emotion"].get(en_dom, 0)
            if zh_conf > en_conf and (zh_conf - en_conf) > 0.15:
                en["sentiment"]["label"] = zh_label
                changed += 1
                pairs_fixed += 1
            elif en_conf > zh_conf and (en_conf - zh_conf) > 0.15:
                zh["sentiment"]["label"] = en_label
                changed += 1
                pairs_fixed += 1
    return {"changed": changed, "pairs_fixed": pairs_fixed}


def soft_align(predictions: list[dict], alpha: float = 0.15) -> None:
    """Blend emotion distributions between zh/en sides.
    
    zh_new = (1-α) * zh + α * en
    en_new = α * zh + (1-α) * en
    """
    for p in predictions:
        zh_em = p["zh"]["emotion"]
        en_em = p["en"]["emotion"]
        for k in EMOTION_KEYS:
            zv = zh_em.get(k, 0)
            ev = en_em.get(k, 0)
            zh_em[k] = (1 - alpha) * zv + alpha * ev
            en_em[k] = alpha * zv + (1 - alpha) * ev


def apply(predictions: list[dict], alpha: float = 0.15) -> dict:
    """Apply full H-REC+SA pipeline: reconcile first, then soft align.
    
    Returns: {"reconciled": dict, "soft_aligned": "ok"}
    """
    rec_info = reconcile(predictions)
    soft_align(predictions, alpha)
    return {"reconciled": rec_info, "soft_aligned": "ok"}
