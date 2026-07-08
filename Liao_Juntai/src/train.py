"""
训练脚本
联合训练中英文数据，支持:
  - QLoRA 微调
  - 多任务联合训练
  - 验证评估
  - 早停与 checkpoint 保存
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

# 添加项目根目录到 path（必须在 import src.* 之前）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.paths import PROJECT_ROOT, resolve_path

from src.data.dataset import (
    load_jsonl,
    MultilingualSentimentDataset,
    SentimentDataset,
    LABEL2ID,
    ID2LABEL,
    EMOTION_KEYS,
)
from src.model.model import SentimentModel, SentimentModelConfig, load_tokenizer
from src.metrics.metrics import compute_task1_score, mae_point, pearson_corr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="BCCL-CSA 2026 训练脚本")

    # 数据
    parser.add_argument("--data_dir", type=str,
                        default=os.path.join(PROJECT_ROOT, "release_data"),
                        help="数据目录")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(PROJECT_ROOT, "outputs"),
                        help="输出目录")

    # 模型
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B",
                        help="基础模型名称")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument("--no_4bit", action="store_true", help="禁用 4-bit 量化")

    # 训练
    parser.add_argument("--batch_size", type=int, default=8, help="训练 batch size")
    parser.add_argument("--eval_batch_size", type=int, default=16, help="验证 batch size")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数")
    parser.add_argument("--lr", type=float, default=2e-4, help="学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="warmup 比例")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--max_length", type=int, default=256, help="最大序列长度")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2,
                        help="梯度累积步数")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="梯度裁剪")

    # 损失权重
    parser.add_argument("--alpha_sentiment", type=float, default=1.0, help="情感分类损失权重")
    parser.add_argument("--beta_point", type=float, default=0.5, help="情感强度回归损失权重")
    parser.add_argument("--gamma_emotion", type=float, default=1.0, help="情绪分布损失权重")

    # 其他
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--save_steps", type=int, default=500, help="保存 checkpoint 步数")
    parser.add_argument("--eval_steps", type=int, default=200, help="验证步数")
    parser.add_argument("--logging_steps", type=int, default=50, help="日志步数")
    parser.add_argument("--early_stopping_patience", type=int, default=5,
                        help="早停耐心（验证轮数）")
    parser.add_argument("--use_wandb", action="store_true", help="使用 wandb 记录")

    return parser.parse_args()


def set_seed(seed: int):
    """设置随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def validate(
    model: SentimentModel,
    dataloader: DataLoader,
    device: torch.device,
    desc: str = "Validating",
) -> Dict[str, float]:
    """验证函数"""
    model.eval()
    all_preds = []
    all_labels = []
    all_pred_emotions = []
    all_true_emotions = []
    all_pred_points = []
    all_true_points = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc, leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model.forward(input_ids, attention_mask)

            # 收集预测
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

    # 计算指标
    metrics = compute_task1_score(all_labels, all_preds, all_pred_emotions, all_true_emotions)
    metrics["mae_point"] = mae_point(all_pred_points, all_true_points)
    metrics["pearson_corr"] = pearson_corr(all_pred_points, all_true_points)

    return metrics


def train(args):
    """主训练函数"""
    args.data_dir = resolve_path(args.data_dir)
    args.output_dir = resolve_path(args.output_dir)

    set_seed(args.seed)

    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"run_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # 保存参数
    with open(os.path.join(output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    # 加载数据
    logger.info("加载数据...")
    train_zh = load_jsonl(os.path.join(args.data_dir, "task1", "zh_train.jsonl"))
    train_en = load_jsonl(os.path.join(args.data_dir, "task1", "en_train.jsonl"))
    dev_zh = load_jsonl(os.path.join(args.data_dir, "task1", "zh_dev.jsonl"))
    dev_en = load_jsonl(os.path.join(args.data_dir, "task1", "en_dev.jsonl"))

    logger.info(f"训练集 - 中文: {len(train_zh)}, 英文: {len(train_en)}")
    logger.info(f"验证集 - 中文: {len(dev_zh)}, 英文: {len(dev_en)}")

    # 加载 tokenizer 和模型
    logger.info(f"加载模型: {args.model_name}")
    tokenizer = load_tokenizer(args.model_name)

    model_config = SentimentModelConfig(
        base_model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_4bit=not args.no_4bit,
        max_length=args.max_length,
        alpha_sentiment=args.alpha_sentiment,
        beta_point=args.beta_point,
        gamma_emotion=args.gamma_emotion,
    )

    model = SentimentModel(model_config)
    logger.info(f"可训练参数: {model.get_trainable_params():,}")
    logger.info(f"总参数: {model.get_total_params():,}")

    # 创建数据集
    train_dataset = MultilingualSentimentDataset(
        zh_data=train_zh,
        en_data=train_en,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    # 分别创建中英文验证集
    dev_dataset_zh = SentimentDataset(
        dev_zh, tokenizer, max_length=args.max_length, lang="zh"
    )
    dev_dataset_en = SentimentDataset(
        dev_en, tokenizer, max_length=args.max_length, lang="en"
    )

    # 创建 dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    dev_loader_zh = DataLoader(
        dev_dataset_zh,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    dev_loader_en = DataLoader(
        dev_dataset_en,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # 优化器与调度器
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps = len(train_loader) * args.epochs // args.gradient_accumulation_steps
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=args.warmup_ratio,
    )

    # 训练循环
    logger.info(f"开始训练, 总步数: {total_steps}, warmup: {warmup_steps}")
    global_step = 0
    best_score = -float("inf")
    best_epoch = 0
    patience_counter = 0

    # GPU 温度保护
    def get_gpu_temp():
        try:
            import subprocess
            r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
            return int(r.stdout.strip())
        except: return 0

    COOL_TEMP = 75   # 超过此温度暂停降温
    IDLE_TEMP = 60   # 降温到此温度继续
    COOL_PAUSE = 30  # 每次暂停30秒

    for epoch in range(args.epochs):
        # 每轮开始前检查温度
        temp = get_gpu_temp()
        if temp > COOL_TEMP:
            logger.info(f"GPU {temp}°C 过热，暂停降温至 {IDLE_TEMP}°C...")
            while get_gpu_temp() > IDLE_TEMP:
                import time; time.sleep(10)
            logger.info(f"GPU {get_gpu_temp()}°C，继续训练")
        model.train()
        epoch_losses = {"loss_ce": [], "loss_mse": [], "loss_kl": [], "loss_total": []}

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for step, batch in enumerate(progress_bar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            sentiment_label = batch["sentiment_label"].to(device)
            sentiment_point = batch["sentiment_point"].to(device)
            emotion = batch["emotion"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                sentiment_label=sentiment_label,
                sentiment_point=sentiment_point,
                emotion=emotion,
            )

            loss = outputs["loss"] / args.gradient_accumulation_steps
            loss.backward()

            # 记录损失
            for k, v in outputs["loss_dict"].items():
                epoch_losses[k].append(v)

            if (step + 1) % args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # 日志
                if global_step % args.logging_steps == 0:
                    avg_losses = {k: np.mean(v[-100:]) for k, v in epoch_losses.items()}
                    lr = scheduler.get_last_lr()[0]
                    progress_bar.set_postfix(
                        loss=f"{avg_losses['loss_total']:.4f}",
                        lr=f"{lr:.2e}",
                        temp=f"{get_gpu_temp()}°C",
                    )
                    # 温度保护：超过阈值暂停降温
                    if get_gpu_temp() > COOL_TEMP:
                        logger.info(f"GPU {get_gpu_temp()}°C 过热，暂停 {COOL_PAUSE}s 降温...")
                        import time; time.sleep(COOL_PAUSE)

                # 验证
                if global_step % args.eval_steps == 0:
                    logger.info(f"\n--- Step {global_step} 验证 ---")
                    zh_metrics = validate(model, dev_loader_zh, device, desc="Validating ZH")
                    en_metrics = validate(model, dev_loader_en, device, desc="Validating EN")

                    avg_score = (zh_metrics["task_score"] + en_metrics["task_score"]) / 2

                    logger.info(f"  中文 - F1: {zh_metrics['macro_f1']:.4f}, "
                                f"EMOS: {zh_metrics['EMOS']:.4f}, "
                                f"Acc: {zh_metrics['accuracy']:.4f}, "
                                f"Score: {zh_metrics['task_score']:.4f}")
                    logger.info(f"  英文 - F1: {en_metrics['macro_f1']:.4f}, "
                                f"EMOS: {en_metrics['EMOS']:.4f}, "
                                f"Acc: {en_metrics['accuracy']:.4f}, "
                                f"Score: {en_metrics['task_score']:.4f}")
                    logger.info(f"  平均 Score: {avg_score:.4f}")

                    # 保存最佳模型
                    if avg_score > best_score:
                        best_score = avg_score
                        best_epoch = epoch
                        patience_counter = 0

                        # 保存模型
                        save_path = os.path.join(output_dir, "best_model")
                        os.makedirs(save_path, exist_ok=True)
                        model.base_model.save_pretrained(save_path)
                        torch.save(model.task_head.state_dict(),
                                   os.path.join(save_path, "task_head.pt"))
                        tokenizer.save_pretrained(save_path)
                        logger.info(f"  保存最佳模型到 {save_path} (Score: {avg_score:.4f})")
                    else:
                        patience_counter += 1

                    model.train()

        # Epoch 结束
        epoch_avg = {k: np.mean(v) for k, v in epoch_losses.items()}
        logger.info(f"Epoch {epoch+1} 完成 - 平均损失: {epoch_avg}")

        # 早停检查
        if patience_counter >= args.early_stopping_patience:
            logger.info(f"早停触发! 最佳 Score: {best_score:.4f} at epoch {best_epoch+1}")
            break

    logger.info(f"训练完成! 最佳验证 Score: {best_score:.4f}")
    return output_dir


if __name__ == "__main__":
    args = parse_args()
    train(args)
