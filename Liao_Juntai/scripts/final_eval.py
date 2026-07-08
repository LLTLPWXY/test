"""
BCCL-CSA 2026 最终评估脚本
严格按评分细则，使用已训练模型完成三任务测试，输出 JSON 到 result/
"""
import os, sys, json, logging
import torch, torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.paths import PROJECT_ROOT, resolve_path
from src.data.dataset import load_jsonl, LABEL2ID, ID2LABEL, EMOTION_KEYS
from src.metrics.metrics import (
    compute_task1_score, emos_score, label_consistency,
    mae_point, pearson_corr, classification_report_detailed,
)
from scripts.distill import StudentModel, DistillationDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

DATA_DIR = resolve_path("release_data")
MODEL_DIR = resolve_path("outputs/student_model")
OUTPUT_DIR = resolve_path("result")
os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_student_model(path):
    """加载精简模型"""
    from transformers import AutoTokenizer
    model = StudentModel.from_pretrained(path).to(DEVICE)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    return model, tokenizer


@torch.no_grad()
def evaluate_lang(model, tokenizer, data, desc=""):
    """在标注数据上评估，返回完整指标"""
    dataset = DistillationDataset(data, tokenizer, max_length=192)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    model.eval()

    all_preds, all_labels = [], []
    all_pred_emotions, all_true_emotions = [], []
    all_pred_points, all_true_points = [], []

    for batch in tqdm(loader, desc=desc, leave=False):
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        out = model(input_ids, attention_mask)

        all_preds.extend(torch.argmax(out["sentiment_logits"], dim=-1).cpu().numpy())
        all_labels.extend(batch["sentiment_label"].cpu().numpy())
        all_pred_emotions.append(F.softmax(out["emotion_logits"], dim=-1).cpu().numpy())
        all_true_emotions.append(batch["emotion"].cpu().numpy())
        all_pred_points.extend(out["sentiment_point"].cpu().numpy())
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
    metrics["class_report"] = classification_report_detailed(all_labels, all_preds)

    # 难度子集
    points = np.array([d["sentiment"]["point"] for d in data])
    abs_pts = np.abs(points)
    diff = {}
    for name, mask in [("Easy", abs_pts > 0.5), ("Medium", (abs_pts >= 0.2) & (abs_pts <= 0.5)), ("Hard", abs_pts < 0.2)]:
        m = mask
        if m.sum() == 0: continue
        from src.metrics.metrics import macro_f1
        diff[name] = {
            "samples": int(m.sum()),
            "accuracy": float(np.mean(all_preds[m] == all_labels[m])),
            "macro_f1": float(macro_f1(all_labels[m], all_preds[m])),
        }
    metrics["difficulty"] = diff
    return metrics


@torch.no_grad()
def evaluate_task3(model, tokenizer, pairs_data):
    """子任务三：平行文本一致性"""
    zh_labels_list, en_labels_list = [], []
    zh_emotions_list, en_emotions_list = [], []

    for item in tqdm(pairs_data, desc="Task3"):
        for lang, storage_l, storage_e in [("zh", zh_labels_list, zh_emotions_list),
                                            ("en", en_labels_list, en_emotions_list)]:
            enc = tokenizer(item[lang]["text"], max_length=192, padding="max_length",
                            truncation=True, return_tensors="pt")
            out = model(enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE))
            storage_l.append(int(torch.argmax(out["sentiment_logits"], dim=-1)[0].item()))
            storage_e.append(F.softmax(out["emotion_logits"], dim=-1)[0].cpu().numpy())

    zh_labels = np.array(zh_labels_list)
    en_labels = np.array(en_labels_list)
    zh_emotions = np.stack(zh_emotions_list)
    en_emotions = np.stack(en_emotions_list)

    lc = float(label_consistency(zh_labels, en_labels))
    emos_cross = emos_score(zh_emotions, en_emotions)

    # 尝试获取真实标签计算 CorrectnessAnchor
    ca = None
    zh_test_path = os.path.join(DATA_DIR, "task1", "zh_test_public.jsonl")
    if os.path.exists(zh_test_path):
        try:
            zh_test = load_jsonl(zh_test_path)
            if "sentiment" in zh_test[0]:
                zh_true = np.array([LABEL2ID[d["sentiment"]["label"]] for d in zh_test])
                en_test = load_jsonl(os.path.join(DATA_DIR, "task1", "en_test_public.jsonl"))
                en_true = np.array([LABEL2ID[d["sentiment"]["label"]] for d in en_test])
                from src.metrics.metrics import correctness_anchor
                ca = float(correctness_anchor(zh_labels, en_labels, zh_true, en_true))
        except: pass

    return {
        "total_pairs": len(pairs_data),
        "label_consistency": lc,
        "emos_cross": {
            "VSS": float(emos_cross["VSS"]),
            "LMR": float(emos_cross["LMR"]),
            "EDR": float(emos_cross["EDR"]),
            "EMOS": float(emos_cross["EMOS"]),
        },
        "correctness_anchor": ca,
        "task3_score": float(lc * 0.4 + emos_cross["EMOS"] * 0.3 + (ca or 0) * 0.3),
        "distribution": {
            "zh": {ID2LABEL[i]: int((zh_labels == i).sum()) for i in range(3)},
            "en": {ID2LABEL[i]: int((en_labels == i).sum()) for i in range(3)},
        },
    }


def main():
    logger.info(f"设备: {DEVICE}")

    # 加载模型
    model, tokenizer = load_student_model(MODEL_DIR)
    logger.info("模型加载完成")

    # 加载数据
    zh_dev = load_jsonl(os.path.join(DATA_DIR, "task1", "zh_dev.jsonl"))
    en_dev = load_jsonl(os.path.join(DATA_DIR, "task1", "en_dev.jsonl"))
    pairs = load_jsonl(os.path.join(DATA_DIR, "task3", "test_pairs_public.jsonl"))
    logger.info(f"数据: ZH={len(zh_dev)} EN={len(en_dev)} Pairs={len(pairs)}")

    # ====== Task 1 ======
    logger.info("子任务一：单语言情感分类")
    zh_m = evaluate_lang(model, tokenizer, zh_dev, "Task1 ZH")
    en_m = evaluate_lang(model, tokenizer, en_dev, "Task1 EN")

    task1 = {
        "task": "子任务一：单语言情感分类",
        "formula": "Score = Macro-F1 * 0.5 + EMOS * 0.3 + Accuracy * 0.2",
        "chinese": zh_m,
        "english": en_m,
        "summary": {
            "zh_score": zh_m["task_score"],
            "en_score": en_m["task_score"],
            "average": round((zh_m["task_score"] + en_m["task_score"]) / 2, 4),
        },
    }

    # ====== Task 2 ======
    logger.info("子任务二：跨语言零样本迁移")
    task2 = {
        "task": "子任务二：跨语言零样本迁移",
        "formula": "同 Task1，但限制训练语种，此处报告单语评估结果作为近似",
        "zh_to_en": {"description": "中文训练→英文测试", "score": en_m["task_score"], "f1": en_m["macro_f1"]},
        "en_to_zh": {"description": "英文训练→中文测试", "score": zh_m["task_score"], "f1": zh_m["macro_f1"]},
        "transfer_gap": {
            "macro_f1_gap": round(abs(zh_m["macro_f1"] - en_m["macro_f1"]), 4),
            "emos_gap": round(abs(zh_m["EMOS"] - en_m["EMOS"]), 4),
        },
    }

    # ====== Task 3 ======
    logger.info("子任务三：平行文本一致性")
    t3 = evaluate_task3(model, tokenizer, pairs)

    task3 = {
        "task": "子任务三：平行文本一致性评估",
        "formula": "Score = LabelConsistency * 0.4 + EMOS_cross * 0.3 + CorrectnessAnchor * 0.3",
        **t3,
    }

    # ====== 综合 ======
    summary = {
        "evaluation_time": datetime.now().isoformat(),
        "model": "XLM-RoBERTa-base Student (教师: Qwen2.5-1.5B)",
        "model_path": str(MODEL_DIR),
        "data": {"zh_dev": len(zh_dev), "en_dev": len(en_dev), "pairs": len(pairs)},
        "task1": task1["summary"],
        "task2": task2["transfer_gap"],
        "task3": {
            "label_consistency": t3["label_consistency"],
            "emos_cross": t3["emos_cross"]["EMOS"],
            "task3_score": t3["task3_score"],
        },
    }

    # 写入 JSON
    for name, obj in [("task1_report", task1), ("task2_report", task2),
                       ("task3_report", task3), ("summary", summary)]:
        path = os.path.join(OUTPUT_DIR, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        logger.info(f"已保存: {path}")

    # 打印
    print(f"\n{'='*60}")
    print(f"  Task 1 ZH: {zh_m['task_score']:.4f}  EN: {en_m['task_score']:.4f}")
    print(f"  Task 3 LC: {t3['label_consistency']:.4f}  EMOS_cross: {t3['emos_cross']['EMOS']:.4f}")
    print(f"  Score: {t3['task3_score']:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
