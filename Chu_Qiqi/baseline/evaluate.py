import math
from typing import Any

import numpy as np

from config import EMOTION_KEYS, SENTIMENT_LABELS


def compute_f1_per_label(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    f1_scores = {}
    for label in SENTIMENT_LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores[label] = f1
    return f1_scores


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    f1_scores = compute_f1_per_label(y_true, y_pred)
    return float(np.mean(list(f1_scores.values())))


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_arr = np.array(a)
    b_arr = np.array(b)
    dot = np.dot(a_arr, b_arr)
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def vss(pred_emotions: list[dict[str, float]],
        true_emotions: list[dict[str, float]]) -> float:
    similarities = []
    for pred, true in zip(pred_emotions, true_emotions):
        pred_vec = [pred[k] for k in EMOTION_KEYS]
        true_vec = [true[k] for k in EMOTION_KEYS]
        sim = cosine_similarity(pred_vec, true_vec)
        similarities.append((sim + 1.0) / 2.0)
    return float(np.mean(similarities))


def lmr(pred_emotions: list[dict[str, float]],
        true_emotions: list[dict[str, float]]) -> float:
    correct = 0
    for pred, true in zip(pred_emotions, true_emotions):
        pred_max = max(EMOTION_KEYS, key=lambda k: pred.get(k, 0))
        true_max = max(EMOTION_KEYS, key=lambda k: true.get(k, 0))
        if pred_max == true_max:
            correct += 1
    return correct / len(pred_emotions) if pred_emotions else 0.0


def js_divergence(p: list[float], q: list[float]) -> float:
    p_arr = np.array(p)
    q_arr = np.array(q)
    m_arr = (p_arr + q_arr) / 2
    def kl(a, b):
        a = np.clip(a, 1e-10, 1)
        b = np.clip(b, 1e-10, 1)
        return np.sum(a * np.log(a / b))
    return float(0.5 * kl(p_arr, m_arr) + 0.5 * kl(q_arr, m_arr))


def edr(pred_emotions: list[dict[str, float]],
        true_emotions: list[dict[str, float]]) -> float:
    similarities = []
    for pred, true in zip(pred_emotions, true_emotions):
        pred_vec = [pred[k] for k in EMOTION_KEYS]
        true_vec = [true[k] for k in EMOTION_KEYS]
        js = js_divergence(pred_vec, true_vec)
        sim = 1.0 / (1.0 + js)
        similarities.append(sim)
    return float(np.mean(similarities))


def emos(pred_emotions: list[dict[str, float]],
         true_emotions: list[dict[str, float]]) -> float:
    v = vss(pred_emotions, true_emotions)
    l = lmr(pred_emotions, true_emotions)
    e = edr(pred_emotions, true_emotions)
    return (v + l + e) / 3.0


def score_task1_or_2(y_true_label: list[str], y_pred_label: list[str],
                     pred_emotions: list[dict[str, float]],
                     true_emotions: list[dict[str, float]]) -> dict[str, float]:
    mf1 = macro_f1(y_true_label, y_pred_label)
    acc = accuracy(y_true_label, y_pred_label)
    emos_score = emos(pred_emotions, true_emotions)
    total = mf1 * 0.5 + emos_score * 0.3 + acc * 0.2
    return {
        "macro_f1": round(mf1, 4),
        "accuracy": round(acc, 4),
        "emos": round(emos_score, 4),
        "vss": round(vss(pred_emotions, true_emotions), 4),
        "lmr": round(lmr(pred_emotions, true_emotions), 4),
        "edr": round(edr(pred_emotions, true_emotions), 4),
        "score": round(total, 4),
    }


def label_consistency(zh_labels: list[str], en_labels: list[str]) -> float:
    return sum(1 for z, e in zip(zh_labels, en_labels) if z == e) / len(zh_labels)


def emos_cross(zh_emotions: list[dict[str, float]],
               en_emotions: list[dict[str, float]]) -> float:
    return emos(zh_emotions, en_emotions)


def correctness_anchor(zh_labels: list[str], en_labels: list[str],
                       zh_true_labels: list[str],
                       en_true_labels: list[str]) -> float:
    count = 0
    for zl, el, zt, et in zip(zh_labels, en_labels, zh_true_labels, en_true_labels):
        if zl == el and (zl == zt or el == et):
            count += 1
    return count / len(zh_labels)


def score_task3(predictions: list[dict],
                true_zh_labels: list[str],
                true_en_labels: list[str],
                true_zh_emotions: list[dict[str, float]],
                true_en_emotions: list[dict[str, float]]) -> dict[str, float]:
    zh_labels = [p["zh"]["sentiment"]["label"] for p in predictions]
    en_labels = [p["en"]["sentiment"]["label"] for p in predictions]
    zh_emotions = [p["zh"]["emotion"] for p in predictions]
    en_emotions = [p["en"]["emotion"] for p in predictions]

    lc = label_consistency(zh_labels, en_labels)
    ec = emos_cross(zh_emotions, en_emotions)
    ca = correctness_anchor(zh_labels, en_labels, true_zh_labels, true_en_labels)

    total = lc * 0.4 + ec * 0.3 + ca * 0.3
    return {
        "label_consistency": round(lc, 4),
        "emos_cross": round(ec, 4),
        "correctness_anchor": round(ca, 4),
        "score": round(total, 4),
    }


def task3_detailed_report(predictions: list[dict],
                          true_zh_labels: list[str],
                          true_en_labels: list[str],
                          true_zh_emotions: list[dict[str, float]],
                          true_en_emotions: list[dict[str, float]]) -> dict:
    zh_labels = [p["zh"]["sentiment"]["label"] for p in predictions]
    en_labels = [p["en"]["sentiment"]["label"] for p in predictions]
    zh_emotions = [p["zh"]["emotion"] for p in predictions]
    en_emotions = [p["en"]["emotion"] for p in predictions]

    lc = label_consistency(zh_labels, en_labels)
    ec = emos_cross(zh_emotions, en_emotions)
    ec_vss = vss(zh_emotions, en_emotions)
    ec_lmr = lmr(zh_emotions, en_emotions)
    ec_edr = edr(zh_emotions, en_emotions)
    ca = correctness_anchor(zh_labels, en_labels, true_zh_labels, true_en_labels)
    total = lc * 0.4 + ec * 0.3 + ca * 0.3

    per_sample = []
    for i, p in enumerate(predictions):
        zl = zh_labels[i]
        el = en_labels[i]
        zt = true_zh_labels[i] if i < len(true_zh_labels) else "unknown"
        et = true_en_labels[i] if i < len(true_en_labels) else "unknown"
        consistent = zl == el
        zh_correct = zl == zt
        en_correct = el == et
        anchor = consistent and (zh_correct or en_correct)
        per_sample.append({
            "id": p["id"],
            "zh_pred": zl,
            "en_pred": el,
            "zh_true": zt,
            "en_true": et,
            "consistent": consistent,
            "zh_correct": zh_correct,
            "en_correct": en_correct,
            "anchor_satisfied": anchor,
        })

    # Distribution analysis
    consistent_count = sum(1 for s in per_sample if s["consistent"])
    anchor_count = sum(1 for s in per_sample if s["anchor_satisfied"])
    zh_correct_count = sum(1 for s in per_sample if s["zh_correct"])
    en_correct_count = sum(1 for s in per_sample if s["en_correct"])

    # Confusion matrix: (zh_pred, en_pred) vs (zh_true, en_true)
    pair_mismatch = []
    for s in per_sample:
        if not s["consistent"]:
            pair_mismatch.append(s["id"])

    return {
        "summary": {
            "label_consistency": round(lc, 4),
            "emos_cross": round(ec, 4),
            "emos_cross_vss": round(ec_vss, 4),
            "emos_cross_lmr": round(ec_lmr, 4),
            "emos_cross_edr": round(ec_edr, 4),
            "correctness_anchor": round(ca, 4),
            "score": round(total, 4),
            "n_pairs": len(predictions),
            "n_consistent": consistent_count,
            "n_anchor_satisfied": anchor_count,
            "zh_accuracy": round(zh_correct_count / len(predictions), 4) if predictions else 0,
            "en_accuracy": round(en_correct_count / len(predictions), 4) if predictions else 0,
        },
        "per_sample": per_sample,
        "inconsistent_ids": pair_mismatch,
    }
