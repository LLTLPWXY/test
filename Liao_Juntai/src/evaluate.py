"""
本地验证脚本
在验证集上评估模型性能，输出详细指标报告
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.paths import PROJECT_ROOT, resolve_path

from src.data.dataset import (
    load_jsonl,
    SentimentDataset,
    ID2LABEL,
    EMOTION_KEYS,
    analyze_dataset,
)
from src.model.model import SentimentModel, SentimentModelConfig, load_tokenizer
from src.metrics.metrics import (
    compute_task1_score,
    compute_task3_score,
    mae_point,
    pearson_corr,
    classification_report_detailed,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="BCCL-CSA 2026 验证脚本")

    parser.add_argument("--data_dir", type=str, required=True, help="数据目录")
    parser.add_argument("--model_dir", type=str, required=True, help="模型目录")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--no_4bit", action="store_true")
    parser.add_argument("--lang", type=str, default="both",
                        choices=["zh", "en", "both"],
                        help="评估语言")
    parser.add_argument("--difficulty_analysis", action="store_true",
                        help="进行难度子集分析")

    return parser.parse_args()


@torch.no_grad()
def evaluate_lang(
    model: SentimentModel,
    data: list,
    tokenizer,
    device: torch.device,
    args,
    lang: str,
) -> Dict:
    """评估单种语言"""
    dataset = SentimentDataset(data, tokenizer, max_length=args.max_length, lang=lang, has_labels=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model.eval()
    all_preds = []
    all_labels = []
    all_pred_emotions = []
    all_true_emotions = []
    all_pred_points = []
    all_true_points = []

    for batch in tqdm(loader, desc=f"Evaluating {lang.upper()}"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model.forward(input_ids, attention_mask)

        sentiment_label = torch.argmax(outputs["sentiment_logits"], dim=-1)
        emotion_probs = F.softmax(outputs["emotion_logits"], dim=-1)

        all_preds.extend(sentiment_label.cpu().numpy())
        all_labels.extend(batch["sentiment_label"].cpu().numpy())
        all_pred_emotions.append(emotion_probs.cpu().numpy())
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

    return metrics, all_preds, all_labels, all_pred_emotions, all_true_emotions, all_pred_points, all_true_points


def print_report(lang: str, metrics: Dict):
    """打印详细报告"""
    print(f"\n{'='*60}")
    print(f"  {lang.upper()} 验证结果")
    print(f"{'='*60}")
    print(f"  Macro-F1:      {metrics['macro_f1']:.4f}")
    print(f"  Accuracy:       {metrics['accuracy']:.4f}")
    print(f"  Precision(M):   {metrics['precision_macro']:.4f}")
    print(f"  Recall(M):      {metrics['recall_macro']:.4f}")
    print(f"  ---")
    print(f"  EMOS Score:     {metrics['EMOS']:.4f}")
    print(f"    - VSS:         {metrics['VSS']:.4f}")
    print(f"    - LMR:         {metrics['LMR']:.4f}")
    print(f"    - EDR:         {metrics['EDR']:.4f}")
    print(f"    - JS Div:      {metrics['mean_js_divergence']:.4f}")
    print(f"  ---")
    print(f"  MAE (point):    {metrics['mae_point']:.4f}")
    print(f"  Pearson r:      {metrics['pearson_corr']:.4f}")
    print(f"  ---")
    print(f"  ★ Task Score:   {metrics['task_score']:.4f}")
    print(f"{'='*60}")


def difficulty_analysis(
    data: list,
    all_preds: np.ndarray,
    all_labels: np.ndarray,
):
    """难度子集分析 (Easy/Medium/Hard)"""
    points = np.array([d["sentiment"]["point"] for d in data])
    abs_points = np.abs(points)

    easy_mask = abs_points > 0.5
    medium_mask = (abs_points >= 0.2) & (abs_points <= 0.5)
    hard_mask = abs_points < 0.2

    subsets = {"Easy": easy_mask, "Medium": medium_mask, "Hard": hard_mask}

    print(f"\n{'='*60}")
    print(f"  难度子集分析")
    print(f"{'='*60}")

    for name, mask in subsets.items():
        if mask.sum() == 0:
            continue
        acc = np.mean(all_preds[mask] == all_labels[mask])
        # Per-class F1 for this subset
        from src.metrics.metrics import macro_f1
        f1 = macro_f1(all_labels[mask], all_preds[mask])
        print(f"  {name:8s}: {mask.sum():4d} 样本 | Acc: {acc:.4f} | Macro-F1: {f1:.4f}")


def main():
    args = parse_args()
    args.data_dir = resolve_path(args.data_dir)
    args.model_dir = resolve_path(args.model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    # 加载模型
    from src.inference import load_model
    tokenizer = load_tokenizer(args.model_name)
    model = load_model(args.model_dir, args.model_name, not args.no_4bit, device)

    # 加载验证数据
    zh_data = load_jsonl(os.path.join(args.data_dir, "task1", "zh_dev.jsonl"))
    en_data = load_jsonl(os.path.join(args.data_dir, "task1", "en_dev.jsonl"))

    # 评估
    if args.lang in ("zh", "both"):
        zh_metrics, zh_preds, zh_labels, *_ = evaluate_lang(model, zh_data, tokenizer, device, args, "zh")
        print_report("中文", zh_metrics)

        # 详细分类报告
        report = classification_report_detailed(zh_labels, zh_preds)
        print(f"\n  各类别F1:")
        for cls_name, cls_metrics in report.items():
            print(f"    {cls_name:10s}: F1={cls_metrics['f1']:.4f}, "
                  f"P={cls_metrics['precision']:.4f}, R={cls_metrics['recall']:.4f}, "
                  f"N={cls_metrics['support']}")

        if args.difficulty_analysis:
            difficulty_analysis(zh_data, zh_preds, zh_labels)

    if args.lang in ("en", "both"):
        en_metrics, en_preds, en_labels, *_ = evaluate_lang(model, en_data, tokenizer, device, args, "en")
        print_report("英文", en_metrics)

        report = classification_report_detailed(en_labels, en_preds)
        print(f"\n  各类别F1:")
        for cls_name, cls_metrics in report.items():
            print(f"    {cls_name:10s}: F1={cls_metrics['f1']:.4f}, "
                  f"P={cls_metrics['precision']:.4f}, R={cls_metrics['recall']:.4f}, "
                  f"N={cls_metrics['support']}")

        if args.difficulty_analysis:
            difficulty_analysis(en_data, en_preds, en_labels)

    if args.lang == "both":
        avg_score = (zh_metrics["task_score"] + en_metrics["task_score"]) / 2
        print(f"\n{'='*60}")
        print(f"  中英文平均 Score: {avg_score:.4f}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
