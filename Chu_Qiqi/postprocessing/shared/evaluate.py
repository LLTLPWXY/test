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


def mae_point(pred_points: list[float], true_points: list[float]) -> float:
    return float(np.mean([abs(p - t) for p, t in zip(pred_points, true_points)]))


def pearson_point(pred_points: list[float], true_points: list[float]) -> float:
    if len(pred_points) < 2:
        return 0.0
    p_arr = np.array(pred_points)
    t_arr = np.array(true_points)
    p_std = np.std(p_arr)
    t_std = np.std(t_arr)
    if p_std == 0 or t_std == 0:
        return 0.0
    return float(np.corrcoef(p_arr, t_arr)[0, 1])


def compute_difficulty_subsets(y_true_label: list[str], y_pred_label: list[str],
                                true_points: list[float],
                                pred_emotions: list[dict[str, float]],
                                true_emotions: list[dict[str, float]],
                                zh_true_labels: list[str] | None = None,
                                en_true_labels: list[str] | None = None) -> dict:
    n = len(y_true_label)
    hard_ids, medium_ids, easy_ids = [], [], []
    for i in range(n):
        pt = abs(true_points[i])
        if pt > 0.5:
            easy_ids.append(i)
        elif pt >= 0.2:
            medium_ids.append(i)
        else:
            hard_ids.append(i)
    if zh_true_labels is not None and en_true_labels is not None:
        for i in range(min(n, len(zh_true_labels))):
            if zh_true_labels[i] != en_true_labels[i] and i not in hard_ids:
                hard_ids.append(i)

    def subset_stats(indices):
        if not indices:
            return {"n": 0, "macro_f1": None, "accuracy": None, "emos": None}
        sub_yl = [y_true_label[i] for i in indices]
        sub_yp = [y_pred_label[i] for i in indices]
        sub_em = [pred_emotions[i] for i in indices]
        sub_tm = [true_emotions[i] for i in indices]
        return {
            "n": len(indices),
            "macro_f1": round(macro_f1(sub_yl, sub_yp), 4),
            "accuracy": round(accuracy(sub_yl, sub_yp), 4),
            "emos": round(emos(sub_em, sub_tm), 4),
        }

    return {
        "easy": subset_stats(easy_ids),
        "medium": subset_stats(medium_ids),
        "hard": subset_stats(hard_ids),
    }


def score_task1_or_2(y_true_label: list[str], y_pred_label: list[str],
                     pred_emotions: list[dict[str, float]],
                     true_emotions: list[dict[str, float]],
                     pred_points: list[float] | None = None,
                     true_points: list[float] | None = None) -> dict[str, float]:
    mf1 = macro_f1(y_true_label, y_pred_label)
    acc = accuracy(y_true_label, y_pred_label)
    emos_score = emos(pred_emotions, true_emotions)
    total = mf1 * 0.5 + emos_score * 0.3 + acc * 0.2

    result: dict[str, float] = {
        "macro_f1": round(mf1, 4),
        "accuracy": round(acc, 4),
        "emos": round(emos_score, 4),
        "vss": round(vss(pred_emotions, true_emotions), 4),
        "lmr": round(lmr(pred_emotions, true_emotions), 4),
        "edr": round(edr(pred_emotions, true_emotions), 4),
        "score": round(total, 4),
    }

    if pred_points is not None and true_points is not None:
        result["mae_point"] = round(mae_point(pred_points, true_points), 4)
        result["pearson_point"] = round(pearson_point(pred_points, true_points), 4)

        difficulty = compute_difficulty_subsets(
            y_true_label, y_pred_label, true_points,
            pred_emotions, true_emotions,
        )
        result["difficulty"] = difficulty

    return result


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
                true_en_emotions: list[dict[str, float]],
                true_zh_points: list[float] | None = None,
                true_en_points: list[float] | None = None) -> dict[str, float]:
    zh_labels = [p["zh"]["sentiment"]["label"] for p in predictions]
    en_labels = [p["en"]["sentiment"]["label"] for p in predictions]
    zh_emotions = [p["zh"]["emotion"] for p in predictions]
    en_emotions = [p["en"]["emotion"] for p in predictions]

    lc = label_consistency(zh_labels, en_labels)
    ec = emos_cross(zh_emotions, en_emotions)
    ca = correctness_anchor(zh_labels, en_labels, true_zh_labels, true_en_labels)

    total = lc * 0.4 + ec * 0.3 + ca * 0.3
    result: dict[str, float] = {
        "label_consistency": round(lc, 4),
        "emos_cross": round(ec, 4),
        "emos_cross_vss": round(vss(zh_emotions, en_emotions), 4),
        "emos_cross_lmr": round(lmr(zh_emotions, en_emotions), 4),
        "emos_cross_edr": round(edr(zh_emotions, en_emotions), 4),
        "correctness_anchor": round(ca, 4),
        "score": round(total, 4),
    }

    if true_zh_points is not None and true_en_points is not None:
        zh_mf1 = macro_f1(true_zh_labels, zh_labels)
        en_mf1 = macro_f1(true_en_labels, en_labels)
        zh_acc = accuracy(true_zh_labels, zh_labels)
        en_acc = accuracy(true_en_labels, en_labels)
        result["zh_macro_f1"] = round(zh_mf1, 4)
        result["en_macro_f1"] = round(en_mf1, 4)
        result["zh_accuracy"] = round(zh_acc, 4)
        result["en_accuracy"] = round(en_acc, 4)

    return result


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

    consistent_count = sum(1 for s in per_sample if s["consistent"])
    anchor_count = sum(1 for s in per_sample if s["anchor_satisfied"])
    zh_correct_count = sum(1 for s in per_sample if s["zh_correct"])
    en_correct_count = sum(1 for s in per_sample if s["en_correct"])

    pair_mismatch = []
    for s in per_sample:
        if not s["consistent"]:
            pair_mismatch.append(s["id"])

    n = len(predictions)
    return {
        "summary": {
            "label_consistency": round(lc, 4),
            "emos_cross": round(ec, 4),
            "emos_cross_vss": round(ec_vss, 4),
            "emos_cross_lmr": round(ec_lmr, 4),
            "emos_cross_edr": round(ec_edr, 4),
            "correctness_anchor": round(ca, 4),
            "score": round(total, 4),
            "n_pairs": n,
            "n_consistent": consistent_count,
            "n_anchor_satisfied": anchor_count,
            "zh_accuracy": round(zh_correct_count / n, 4) if n else 0,
            "en_accuracy": round(en_correct_count / n, 4) if n else 0,
        },
        "per_sample": per_sample,
        "inconsistent_ids": pair_mismatch,
    }


def compute_transfer_gap(task1_metrics: dict, task2_metrics: dict) -> dict:
    gaps = {}
    if "task1_zh" in task1_metrics and "task2_en2zh" in task2_metrics:
        t1 = task1_metrics["task1_zh"]
        t2 = task2_metrics["task2_en2zh"]
        if isinstance(t1, dict) and isinstance(t2, dict):
            mf1_gap = round(t1.get("macro_f1", 0) - t2.get("macro_f1", 0), 4)
            score_gap = round(t1.get("score", 0) - t2.get("score", 0), 4)
            gaps["zh_origin_to_en2zh"] = {
                "task1_macro_f1": t1.get("macro_f1"),
                "task2_macro_f1": t2.get("macro_f1"),
                "transfer_gap_mf1": mf1_gap,
                "transfer_gap_score": score_gap,
            }
    if "task1_en" in task1_metrics and "task2_zh2en" in task2_metrics:
        t1 = task1_metrics["task1_en"]
        t2 = task2_metrics["task2_zh2en"]
        if isinstance(t1, dict) and isinstance(t2, dict):
            mf1_gap = round(t1.get("macro_f1", 0) - t2.get("macro_f1", 0), 4)
            score_gap = round(t1.get("score", 0) - t2.get("score", 0), 4)
            gaps["en_origin_to_zh2en"] = {
                "task1_macro_f1": t1.get("macro_f1"),
                "task2_macro_f1": t2.get("macro_f1"),
                "transfer_gap_mf1": mf1_gap,
                "transfer_gap_score": score_gap,
            }
    return gaps
