"""
推理与提交文件生成脚本
生成三个子任务的提交文件:
  - task1_pred.jsonl   (中文/英文单语预测)
  - task2_en2zh_pred.jsonl / task2_zh2en_pred.jsonl (跨语言迁移)
  - task3_pred.jsonl   (平行文本一致性)
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, List

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.paths import PROJECT_ROOT, resolve_path

from src.data.dataset import (
    load_jsonl,
    save_jsonl,
    SentimentDataset,
    ID2LABEL,
    EMOTION_KEYS,
)
from src.model.model import SentimentModel, SentimentModelConfig, load_tokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="BCCL-CSA 2026 推理脚本")

    parser.add_argument("--data_dir", type=str,
                        default=os.path.join(PROJECT_ROOT, "release_data"),
                        help="数据目录")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="训练好的模型目录")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(PROJECT_ROOT, "submissions"),
                        help="提交文件输出目录")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B",
                        help="基础模型名称（用于加载 tokenizer）")
    parser.add_argument("--batch_size", type=int, default=16, help="推理 batch size")
    parser.add_argument("--max_length", type=int, default=256, help="最大序列长度")
    parser.add_argument("--no_4bit", action="store_true", help="禁用 4-bit 量化")
    parser.add_argument("--tasks", type=str, default="1,2,3",
                        help="要运行的任务，逗号分隔 (如 '1,2,3')")

    return parser.parse_args()


def load_model(model_dir: str, base_model_name: str, use_4bit: bool, device: torch.device):
    """加载训练好的模型"""
    logger.info(f"加载模型: {base_model_name}")
    logger.info(f"模型权重目录: {model_dir}")

    config = SentimentModelConfig(
        base_model_name=base_model_name,
        use_4bit=use_4bit,
    )

    model = SentimentModel(config, checkpoint_dir=model_dir)

    if os.path.exists(os.path.join(model_dir, "adapter_config.json")):
        logger.info("  LoRA 权重加载完成")

    # 加载 task head
    head_path = os.path.join(model_dir, "task_head.pt")
    if os.path.exists(head_path):
        head_state = torch.load(head_path, map_location="cpu")
        model.task_head.load_state_dict(head_state)
        logger.info("  Task head 权重加载完成")

    # 4-bit 量化模型使用 device_map="auto"，仅移动 task_head
    if use_4bit:
        model.task_head.to(device)
    else:
        model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_dataset(
    model: SentimentModel,
    dataloader: DataLoader,
    device: torch.device,
    desc: str = "Predicting",
) -> List[Dict]:
    """对数据集进行推理"""
    model.eval()
    results = []

    for batch in tqdm(dataloader, desc=desc):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        ids = batch["id"]

        preds = model.predict(input_ids, attention_mask)

        sentiment_labels = preds["sentiment_label"].cpu().numpy()
        sentiment_points = preds["sentiment_point"].cpu().numpy()
        emotions = preds["emotion"].cpu().numpy()

        for i, sid in enumerate(ids):
            result = {
                "id": int(sid) if isinstance(sid, torch.Tensor) else sid,
                "sentiment": {
                    "label": ID2LABEL[int(sentiment_labels[i])],
                    "point": round(float(sentiment_points[i]), 4),
                },
                "emotion": {
                    k: round(float(emotions[i][j]), 6)
                    for j, k in enumerate(EMOTION_KEYS)
                },
            }
            results.append(result)

    # 按 id 排序
    results.sort(key=lambda x: x["id"])
    return results


def run_task1(
    model: SentimentModel,
    tokenizer,
    data_dir: str,
    output_dir: str,
    device: torch.device,
    args,
):
    """子任务一：单语言情感分类"""
    logger.info("=" * 50)
    logger.info("子任务一：单语言情感分类")

    # 中文测试集
    zh_test_path = os.path.join(data_dir, "task1", "zh_test_public.jsonl")
    en_test_path = os.path.join(data_dir, "task1", "en_test_public.jsonl")

    # === 中文预测 ===
    logger.info("  [1/2] 中文情感分析...")
    zh_data = load_jsonl(zh_test_path)
    zh_dataset = SentimentDataset(zh_data, tokenizer, max_length=args.max_length, lang="zh", has_labels=False)
    zh_loader = DataLoader(zh_dataset, batch_size=args.batch_size, shuffle=False)

    zh_results = predict_dataset(model, zh_loader, device, desc="ZH Prediction")

    zh_output_path = os.path.join(output_dir, "task1_pred.jsonl")
    save_jsonl(zh_output_path, zh_results)
    logger.info(f"  中文预测保存到: {zh_output_path} ({len(zh_results)} 条)")

    # === 英文预测 ===
    logger.info("  [2/2] 英文情感分析...")
    en_data = load_jsonl(en_test_path)
    en_dataset = SentimentDataset(en_data, tokenizer, max_length=args.max_length, lang="en", has_labels=False)
    en_loader = DataLoader(en_dataset, batch_size=args.batch_size, shuffle=False)

    en_results = predict_dataset(model, en_loader, device, desc="EN Prediction")

    en_output_path = os.path.join(output_dir, "task1_en_pred.jsonl")
    save_jsonl(en_output_path, en_results)
    logger.info(f"  英文预测保存到: {en_output_path} ({len(en_results)} 条)")

    return zh_results, en_results


def run_task2(
    model: SentimentModel,
    tokenizer,
    data_dir: str,
    output_dir: str,
    device: torch.device,
    args,
):
    """
    子任务二：跨语言零样本迁移
    - ZH→EN: 英文测试集预测
    - EN→ZH: 中文测试集预测
    （使用同一个模型，分别对两种语言的测试集预测）
    """
    logger.info("=" * 50)
    logger.info("子任务二：跨语言零样本迁移")

    en_test_path = os.path.join(data_dir, "task2", "test_en_public.jsonl")
    zh_test_path = os.path.join(data_dir, "task2", "test_zh_public.jsonl")

    # === ZH→EN: 预测英文 ===
    logger.info("  [1/2] ZH→EN: 英文测试集预测...")
    en_data = load_jsonl(en_test_path)
    en_dataset = SentimentDataset(en_data, tokenizer, max_length=args.max_length, lang="en", has_labels=False)
    en_loader = DataLoader(en_dataset, batch_size=args.batch_size, shuffle=False)
    en_results = predict_dataset(model, en_loader, device, desc="ZH→EN Prediction")

    zh2en_path = os.path.join(output_dir, "task2_zh2en_pred.jsonl")
    save_jsonl(zh2en_path, en_results)
    logger.info(f"  ZH→EN 预测保存到: {zh2en_path} ({len(en_results)} 条)")

    # === EN→ZH: 预测中文 ===
    logger.info("  [2/2] EN→ZH: 中文测试集预测...")
    zh_data = load_jsonl(zh_test_path)
    zh_dataset = SentimentDataset(zh_data, tokenizer, max_length=args.max_length, lang="zh", has_labels=False)
    zh_loader = DataLoader(zh_dataset, batch_size=args.batch_size, shuffle=False)
    zh_results = predict_dataset(model, zh_loader, device, desc="EN→ZH Prediction")

    en2zh_path = os.path.join(output_dir, "task2_en2zh_pred.jsonl")
    save_jsonl(en2zh_path, zh_results)
    logger.info(f"  EN→ZH 预测保存到: {en2zh_path} ({len(zh_results)} 条)")

    return zh_results, en_results


def run_task3(
    model: SentimentModel,
    tokenizer,
    data_dir: str,
    output_dir: str,
    device: torch.device,
    args,
):
    """
    子任务三：平行文本一致性评估
    对每个中英平行句对分别预测中文和英文的情感
    """
    logger.info("=" * 50)
    logger.info("子任务三：平行文本一致性评估")

    pairs_path = os.path.join(data_dir, "task3", "test_pairs_public.jsonl")
    pairs_data = load_jsonl(pairs_path)

    logger.info(f"  加载 {len(pairs_data)} 对平行文本")

    results = []
    model.eval()

    for item in tqdm(pairs_data, desc="Task3 Prediction"):
        zh_text = item["zh"]["text"]
        en_text = item["en"]["text"]

        # 分别编码中英文
        zh_enc = tokenizer(
            zh_text,
            max_length=args.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        en_enc = tokenizer(
            en_text,
            max_length=args.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        zh_input_ids = zh_enc["input_ids"].to(device)
        zh_attention_mask = zh_enc["attention_mask"].to(device)
        en_input_ids = en_enc["input_ids"].to(device)
        en_attention_mask = en_enc["attention_mask"].to(device)

        with torch.no_grad():
            zh_preds = model.predict(zh_input_ids, zh_attention_mask)
            en_preds = model.predict(en_input_ids, en_attention_mask)

        zh_label = ID2LABEL[int(zh_preds["sentiment_label"][0].item())]
        en_label = ID2LABEL[int(en_preds["sentiment_label"][0].item())]

        zh_emotion = {
            k: round(float(zh_preds["emotion"][0][j].item()), 6)
            for j, k in enumerate(EMOTION_KEYS)
        }
        en_emotion = {
            k: round(float(en_preds["emotion"][0][j].item()), 6)
            for j, k in enumerate(EMOTION_KEYS)
        }

        result = {
            "id": item["id"],
            "zh": {
                "sentiment": {"label": zh_label},
                "emotion": zh_emotion,
            },
            "en": {
                "sentiment": {"label": en_label},
                "emotion": en_emotion,
            },
        }
        results.append(result)

    # 按 id 排序
    results.sort(key=lambda x: x["id"])

    output_path = os.path.join(output_dir, "task3_pred.jsonl")
    save_jsonl(output_path, results)
    logger.info(f"  预测保存到: {output_path} ({len(results)} 条)")

    return results


def main():
    args = parse_args()
    args.data_dir = resolve_path(args.data_dir)
    args.model_dir = resolve_path(args.model_dir)
    args.output_dir = resolve_path(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    # 加载 tokenizer 和模型
    tokenizer = load_tokenizer(args.model_name)
    model = load_model(args.model_dir, args.model_name, not args.no_4bit, device)

    tasks = [t.strip() for t in args.tasks.split(",")]

    if "1" in tasks:
        run_task1(model, tokenizer, args.data_dir, args.output_dir, device, args)

    if "2" in tasks:
        run_task2(model, tokenizer, args.data_dir, args.output_dir, device, args)

    if "3" in tasks:
        run_task3(model, tokenizer, args.data_dir, args.output_dir, device, args)

    logger.info(f"\n所有推理完成! 提交文件保存在: {args.output_dir}")


if __name__ == "__main__":
    main()
