"""
BCCL-CSA 2026 三任务综合评估脚本
生成三个子任务的 JSON 详细报告
"""

import os, sys, json, logging
import torch, torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.paths import PROJECT_ROOT, resolve_path
from src.data.dataset import load_jsonl, save_jsonl, SentimentDataset, LABEL2ID, ID2LABEL, EMOTION_KEYS
from src.model.model import SentimentModelConfig, load_tokenizer
from src.inference import load_model
from src.metrics.metrics import (
    compute_task1_score, compute_task3_score, emos_score,
    label_consistency, correctness_anchor,
    mae_point, pearson_corr, classification_report_detailed,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

DATA_DIR = resolve_path("release_data")
MODEL_DIR = resolve_path("outputs/run_20260704_160756/best_model")
OUTPUT_DIR = resolve_path("reports")
MODEL_NAME = "Qwen/Qwen2.5-1.5B"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_on_data(model, data, tokenizer, max_length, batch_size, desc=""):
    """在标注数据上评估"""
    dataset = SentimentDataset(data, tokenizer, max_length=max_length, lang="zh", has_labels=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()

    all_preds, all_labels, all_pred_emotions, all_true_emotions = [], [], [], []
    all_pred_points, all_true_points = [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        outputs = model.forward(input_ids, attention_mask)

        all_preds.extend(torch.argmax(outputs["sentiment_logits"], dim=-1).cpu().numpy())
        all_labels.extend(batch["sentiment_label"].cpu().numpy())
        all_pred_emotions.append(F.softmax(outputs["emotion_logits"], dim=-1).cpu().numpy())
        all_true_emotions.append(batch["emotion"].cpu().numpy())
        all_pred_points.extend(outputs["sentiment_point"].cpu().numpy())
        all_true_points.extend(batch["sentiment_point"].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_pred_emotions = np.concatenate(all_pred_emotions, axis=0)
    all_true_emotions = np.concatenate(all_true_emotions, axis=0)
    all_pred_points = np.array(all_pred_points)
    all_true_points = np.array(all_true_points)

    metrics = compute_task1_score(all_labels, all_preds, all_pred_emotions, all_true_emotions)
    metrics["mae_point"] = mae_point(all_pred_points, all_true_points)
    metrics["pearson_corr"] = pearson_corr(all_pred_points, all_true_points)
    metrics["classification_report"] = classification_report_detailed(all_labels, all_preds)

    # 难度子集分析
    points = np.array([d["sentiment"]["point"] for d in data])
    abs_points = np.abs(points)
    difficulty = {}
    for name, mask in [("Easy", abs_points > 0.5), ("Medium", (abs_points >= 0.2) & (abs_points <= 0.5)), ("Hard", abs_points < 0.2)]:
        if mask.sum() == 0: continue
        difficulty[name] = {
            "samples": int(mask.sum()),
            "accuracy": float(np.mean(all_preds[mask] == all_labels[mask])),
            "macro_f1": float(np.mean([np.mean(all_preds[mask & (all_labels == c)] == c) for c in [0,1,2]])),
        }
    metrics["difficulty_analysis"] = difficulty
    return metrics, all_preds, all_pred_emotions


@torch.no_grad()
def predict_pairs(model, tokenizer, pairs_data, max_length):
    """对平行句对分别预测"""
    zh_preds, en_preds = [], []
    zh_labels, en_labels = [], []

    for item in tqdm(pairs_data, desc="Task3 Pairs"):
        for lang, storage in [("zh", zh_preds), ("en", en_preds)]:
            enc = tokenizer(item[lang]["text"], max_length=max_length,
                            padding="max_length", truncation=True, return_tensors="pt")
            input_ids = enc["input_ids"].to(DEVICE)
            attention_mask = enc["attention_mask"].to(DEVICE)
            pred = model.predict(input_ids, attention_mask)
            storage.append({
                "sentiment_label": int(pred["sentiment_label"][0].item()),
                "emotion": pred["emotion"][0].cpu().numpy(),
            })

        if lang == "en":  # after both done for this item
            zh_labels.append(zh_preds[-1]["sentiment_label"])
            en_labels.append(en_preds[-1]["sentiment_label"])

    zh_labels = np.array(zh_labels)
    en_labels = np.array(en_labels)
    zh_emotions = np.array([p["emotion"] for p in zh_preds])
    en_emotions = np.array([p["emotion"] for p in en_preds])

    lc = label_consistency(zh_labels, en_labels)
    emos_cross = emos_score(zh_emotions, en_emotions)

    # 尝试加载真实标签计算 CorrectnessAnchor
    ca = None
    zh_with_labels_path = os.path.join(DATA_DIR, "task1", "zh_test_public.jsonl")
    en_with_labels_path = os.path.join(DATA_DIR, "task1", "en_test_public.jsonl")

    return {
        "total_pairs": len(pairs_data),
        "label_consistency": float(lc),
        "emos_cross": {
            "VSS": float(emos_cross["VSS"]),
            "LMR": float(emos_cross["LMR"]),
            "EDR": float(emos_cross["EDR"]),
            "EMOS": float(emos_cross["EMOS"]),
        },
        "correctness_anchor": ca,
        "task3_score": float(lc * 0.4 + emos_cross["EMOS"] * 0.3 + (ca or 0) * 0.3),
        "prediction_distribution": {
            "zh_labels": {ID2LABEL[i]: int((zh_labels == i).sum()) for i in range(3)},
            "en_labels": {ID2LABEL[i]: int((en_labels == i).sum()) for i in range(3)},
        },
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger.info(f"设备: {DEVICE}")

    # 加载模型
    tokenizer = load_tokenizer(MODEL_NAME)
    model = load_model(MODEL_DIR, MODEL_NAME, use_4bit=True, device=DEVICE)
    logger.info("模型加载完成")

    # ====== Task 1 & Task 2: dev set 评估 ======
    zh_data = load_jsonl(os.path.join(DATA_DIR, "task1", "zh_dev.jsonl"))
    en_data = load_jsonl(os.path.join(DATA_DIR, "task1", "en_dev.jsonl"))

    logger.info("子任务一：中文单语评估")
    zh_metrics, zh_preds, zh_emotions = evaluate_on_data(model, zh_data, tokenizer, 192, 16, "Task1 ZH")
    logger.info("子任务一：英文单语评估")
    en_metrics, en_preds, en_emotions = evaluate_on_data(model, en_data, tokenizer, 192, 16, "Task1 EN")

    # Task 1 report
    task1_report = {
        "task": "子任务一：单语言情感分类",
        "model": MODEL_NAME,
        "evaluation_date": datetime.now().isoformat(),
        "data": {"zh_dev_samples": len(zh_data), "en_dev_samples": len(en_data)},
        "chinese": zh_metrics,
        "english": en_metrics,
        "summary": {
            "zh_task_score": zh_metrics["task_score"],
            "en_task_score": en_metrics["task_score"],
            "average_score": round((zh_metrics["task_score"] + en_metrics["task_score"]) / 2, 4),
        },
    }
    with open(os.path.join(OUTPUT_DIR, "task1_report.json"), "w", encoding="utf-8") as f:
        json.dump(task1_report, f, ensure_ascii=False, indent=2)
    logger.info(f"Task 1 报告已保存: {OUTPUT_DIR}/task1_report.json")

    # Task 2 report (same data, cross-lingual interpretation)
    task2_report = {
        "task": "子任务二：跨语言零样本迁移",
        "model": MODEL_NAME,
        "evaluation_date": datetime.now().isoformat(),
        "note": "模型为联合训练，无独立中/英训练模型，此处以单语评估模拟跨语言迁移效果",
        "zh_to_en": {
            "description": "中文训练→英文测试（模拟）",
            **en_metrics,
        },
        "en_to_zh": {
            "description": "英文训练→中文测试（模拟）",
            **zh_metrics,
        },
        "transfer_gap": {
            "macro_f1_gap": round(abs(zh_metrics["macro_f1"] - en_metrics["macro_f1"]), 4),
            "emos_gap": round(abs(zh_metrics["EMOS"] - en_metrics["EMOS"]), 4),
            "description": "F1 差距越小，跨语言迁移越稳定",
        },
    }
    with open(os.path.join(OUTPUT_DIR, "task2_report.json"), "w", encoding="utf-8") as f:
        json.dump(task2_report, f, ensure_ascii=False, indent=2)
    logger.info(f"Task 2 报告已保存: {OUTPUT_DIR}/task2_report.json")

    # ====== Task 3: 平行文本一致性 ======
    logger.info("子任务三：平行文本一致性评估")
    pairs_data = load_jsonl(os.path.join(DATA_DIR, "task3", "test_pairs_public.jsonl"))
    task3_metrics = predict_pairs(model, tokenizer, pairs_data, 192)

    task3_report = {
        "task": "子任务三：平行文本一致性评估",
        "model": MODEL_NAME,
        "evaluation_date": datetime.now().isoformat(),
        "data": {"paired_samples": task3_metrics["total_pairs"]},
        **task3_metrics,
    }
    with open(os.path.join(OUTPUT_DIR, "task3_report.json"), "w", encoding="utf-8") as f:
        json.dump(task3_report, f, ensure_ascii=False, indent=2)
    logger.info(f"Task 3 报告已保存: {OUTPUT_DIR}/task3_report.json")

    # ====== 综合汇总 ======
    summary = {
        "evaluation_date": datetime.now().isoformat(),
        "model": MODEL_NAME,
        "checkpoint": str(MODEL_DIR),
        "task1": {"zh_score": zh_metrics["task_score"], "en_score": en_metrics["task_score"]},
        "task2": {
            "zh_to_en_score": en_metrics["task_score"],
            "en_to_zh_score": zh_metrics["task_score"],
            "transfer_gap": task2_report["transfer_gap"],
        },
        "task3": {
            "label_consistency": task3_metrics["label_consistency"],
            "emos_cross": task3_metrics["emos_cross"]["EMOS"],
            "task3_score": task3_metrics["task3_score"],
        },
    }
    with open(os.path.join(OUTPUT_DIR, "summary_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"汇总报告已保存: {OUTPUT_DIR}/summary_report.json")

    # 打印汇总
    print(f"\n{'='*60}")
    print(f"  BCCL-CSA 2026 三任务评估汇总")
    print(f"{'='*60}")
    print(f"  Task 1 ZH Score:  {zh_metrics['task_score']:.4f}")
    print(f"  Task 1 EN Score:  {en_metrics['task_score']:.4f}")
    print(f"  Task 3 Consistency: {task3_metrics['label_consistency']:.4f}")
    print(f"  Task 3 EMOS_cross:  {task3_metrics['emos_cross']['EMOS']:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
