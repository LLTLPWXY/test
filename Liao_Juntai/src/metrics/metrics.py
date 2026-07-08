"""
评分指标模块
实现 BCCL-CSA 2026 官方评分标准:

1. Macro-F1: 对 3 个类别分别计算 F1，取算术平均
2. Accuracy: 预测正确样本数 / 总样本数
3. EMOS (Emotion Model Output Similarity):
   - VSS (值相似度): 余弦相似度
   - LMR (主情感匹配率): argmax 是否一致
   - EDR (分布一致性): 1 - JS 散度
   EMOS = (VSS + LMR + EDR) / 3

综合评分:
  Task1/2 Score = Macro-F1 × 0.5 + EMOS × 0.3 + Accuracy × 0.2
  Task3 Score = LabelConsistency × 0.4 + EMOS_cross × 0.3 + CorrectnessAnchor × 0.3
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Macro-F1: 对 3 个类别分别计算 F1，取算术平均

    Args:
        y_true: 真实标签 (0, 1, 2)
        y_pred: 预测标签 (0, 1, 2)

    Returns:
        Macro-F1 值
    """
    return float(
        f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)
    )


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """准确率"""
    return float(accuracy_score(y_true, y_pred))


def precision_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro Precision"""
    return float(
        precision_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)
    )


def recall_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro Recall"""
    return float(
        recall_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)
    )


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    余弦相似度 (VSS 子指标)

    Args:
        v1, v2: 形状相同的向量

    Returns:
        余弦相似度值 [0, 1]
    """
    dot_product = np.dot(v1, v2)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float((dot_product / (norm1 * norm2) + 1) / 2)  # 归一化到 [0, 1]


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Jensen-Shannon 散度

    Args:
        p, q: 概率分布向量

    Returns:
        JS 散度值
    """
    # 平滑处理，避免 log(0)
    p = np.clip(p, 1e-10, 1.0)
    q = np.clip(q, 1e-10, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def emos_score(
    pred_emotions: np.ndarray,
    true_emotions: np.ndarray,
) -> Dict[str, float]:
    """
    EMOS (Emotion Model Output Similarity) 评分

    EMOS = (VSS + LMR + EDR) / 3

    Args:
        pred_emotions: 预测的情绪分布矩阵 (N, 7)
        true_emotions: 真实的情绪分布矩阵 (N, 7)

    Returns:
        {"VSS": vss, "LMR": lmr, "EDR": edr, "EMOS": emos}
    """
    n_samples = len(pred_emotions)

    if n_samples == 0:
        return {"VSS": 0.0, "LMR": 0.0, "EDR": 0.0, "EMOS": 0.0}

    # VSS: 每对向量的余弦相似度取平均
    vss_vals = []
    for i in range(n_samples):
        vss_vals.append(cosine_similarity(pred_emotions[i], true_emotions[i]))
    vss = float(np.mean(vss_vals))

    # LMR: 主情感匹配率
    pred_dominant = np.argmax(pred_emotions, axis=1)
    true_dominant = np.argmax(true_emotions, axis=1)
    lmr = float(np.mean(pred_dominant == true_dominant))

    # EDR: 分布一致性 (1 - JS 散度均值)
    js_vals = []
    for i in range(n_samples):
        js_vals.append(js_divergence(pred_emotions[i], true_emotions[i]))
    mean_js = float(np.mean(js_vals))
    # JS 散度范围 [0, ln2]，归一化后 1 - normalized_js
    edr = float(1.0 - mean_js / np.log(2))

    emos = (vss + lmr + edr) / 3.0

    return {
        "VSS": vss,
        "LMR": lmr,
        "EDR": edr,
        "EMOS": emos,
        "mean_js_divergence": mean_js,
    }


def compute_task1_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pred_emotions: np.ndarray,
    true_emotions: np.ndarray,
) -> Dict[str, float]:
    """
    子任务一/二综合评分

    Score = Macro-F1 × 0.5 + EMOS × 0.3 + Accuracy × 0.2

    Returns:
        包含各子指标和综合得分的字典
    """
    f1 = macro_f1(y_true, y_pred)
    acc = accuracy(y_true, y_pred)
    emos = emos_score(pred_emotions, true_emotions)

    score = f1 * 0.5 + emos["EMOS"] * 0.3 + acc * 0.2

    return {
        "macro_f1": f1,
        "accuracy": acc,
        "precision_macro": precision_macro(y_true, y_pred),
        "recall_macro": recall_macro(y_true, y_pred),
        **emos,
        "task_score": score,
    }


def label_consistency(
    pred_labels_zh: np.ndarray,
    pred_labels_en: np.ndarray,
) -> float:
    """
    LabelConsistency: 中英标签预测相同的样本数 / 总样本数

    Args:
        pred_labels_zh: 中文预测标签
        pred_labels_en: 英文预测标签

    Returns:
        标签一致性比例
    """
    return float(np.mean(pred_labels_zh == pred_labels_en))


def correctness_anchor(
    pred_labels_zh: np.ndarray,
    pred_labels_en: np.ndarray,
    true_labels_zh: np.ndarray,
    true_labels_en: np.ndarray,
) -> float:
    """
    CorrectnessAnchor: 满足"中英一致 且 至少一个语言预测正确"的样本数 / N

    Args:
        pred_labels_zh, pred_labels_en: 预测标签
        true_labels_zh, true_labels_en: 真实标签

    Returns:
        CorrectnessAnchor 值
    """
    consistent = pred_labels_zh == pred_labels_en
    zh_correct = pred_labels_zh == true_labels_zh
    en_correct = pred_labels_en == true_labels_en
    at_least_one_correct = zh_correct | en_correct
    anchored = consistent & at_least_one_correct
    return float(np.mean(anchored))


def compute_task3_score(
    pred_labels_zh: np.ndarray,
    pred_labels_en: np.ndarray,
    pred_emotions_zh: np.ndarray,
    pred_emotions_en: np.ndarray,
    true_labels_zh: np.ndarray = None,
    true_labels_en: np.ndarray = None,
) -> Dict[str, float]:
    """
    子任务三综合评分

    Score_Pair = LabelConsistency × 0.4 + EMOS_cross × 0.3 + CorrectnessAnchor × 0.3

    Args:
        pred_labels_zh, pred_labels_en: 中英文预测标签
        pred_emotions_zh, pred_emotions_en: 中英文预测情绪分布
        true_labels_zh, true_labels_en: 真实标签（若为测试集则可为 None）

    Returns:
        包含各子指标和综合得分的字典
    """
    lc = label_consistency(pred_labels_zh, pred_labels_en)

    # EMOS_cross: 中英预测之间的一致性
    emos_cross = emos_score(pred_emotions_zh, pred_emotions_en)

    # CorrectnessAnchor
    if true_labels_zh is not None and true_labels_en is not None:
        ca = correctness_anchor(
            pred_labels_zh, pred_labels_en, true_labels_zh, true_labels_en
        )
    else:
        ca = 0.0  # 测试集无标签时无法计算

    score = lc * 0.4 + emos_cross["EMOS"] * 0.3 + ca * 0.3

    return {
        "label_consistency": lc,
        "emos_cross_VSS": emos_cross["VSS"],
        "emos_cross_LMR": emos_cross["LMR"],
        "emos_cross_EDR": emos_cross["EDR"],
        "emos_cross": emos_cross["EMOS"],
        "correctness_anchor": ca,
        "task_score": score,
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pred_emotions: np.ndarray,
    true_emotions: np.ndarray,
) -> Dict[str, float]:
    """便捷函数：计算所有评估指标"""
    return compute_task1_score(y_true, y_pred, pred_emotions, true_emotions)


def mae_point(pred_points: np.ndarray, true_points: np.ndarray) -> float:
    """情感强度数值预测 MAE（补充诊断指标）"""
    return float(np.mean(np.abs(pred_points - true_points)))


def pearson_corr(pred_points: np.ndarray, true_points: np.ndarray) -> float:
    """情感强度 Pearson 相关系数（补充诊断指标）"""
    return float(np.corrcoef(pred_points, true_points)[0, 1])


def classification_report_detailed(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict:
    """详细的分类报告，包含每个类别的 F1"""
    labels = [0, 1, 2]
    label_names = ["negative", "neutral", "positive"]

    report = {}
    for lbl, name in zip(labels, label_names):
        tp = np.sum((y_true == lbl) & (y_pred == lbl))
        fp = np.sum((y_true != lbl) & (y_pred == lbl))
        fn = np.sum((y_true == lbl) & (y_pred != lbl))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        report[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(np.sum(y_true == lbl)),
        }

    return report
