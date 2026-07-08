"""
精简模型训练脚本
基于 XLM-RoBERTa-base 直接训练，模型仅 ~270MB（vs Qwen 3GB），无需额外依赖
"""

import os, sys, json, argparse, logging
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.paths import PROJECT_ROOT, resolve_path
from src.data.dataset import load_jsonl, LABEL2ID, ID2LABEL, EMOTION_KEYS
from src.metrics.metrics import compute_task1_score, classification_report_detailed

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


class StudentModel(nn.Module):
    """精简学生模型: XLM-RoBERTa + 分类头"""

    def __init__(self, base_model_name="xlm-roberta-base", num_classes=3, num_emotions=7, dropout=0.1):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden = self.encoder.config.hidden_size  # 768

        self.dropout = nn.Dropout(dropout)
        self.sentiment_classifier = nn.Linear(hidden, num_classes)
        self.sentiment_regressor = nn.Sequential(nn.Linear(hidden, 192), nn.GELU(), nn.Linear(192, 1), nn.Tanh())
        self.emotion_head = nn.Sequential(nn.Linear(hidden, 384), nn.GELU(), nn.Linear(384, num_emotions))

        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

    def forward(self, input_ids, attention_mask, sentiment_label=None, sentiment_point=None, emotion=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state[:, 0, :]  # [CLS] token
        h = self.dropout(h)

        sent_logits = self.sentiment_classifier(h)
        sent_point = self.sentiment_regressor(h).squeeze(-1)
        emot_logits = self.emotion_head(h)

        loss = None
        if sentiment_label is not None:
            loss_ce = self.ce_loss(sent_logits, sentiment_label)
            loss_mse = self.mse_loss(sent_point, sentiment_point)
            pred_log = F.log_softmax(emot_logits, dim=-1)
            loss_kl = F.kl_div(pred_log, emotion, reduction="batchmean")
            loss = loss_ce + 0.5 * loss_mse + loss_kl

        return {"sentiment_logits": sent_logits, "sentiment_point": sent_point,
                "emotion_logits": emot_logits, "loss": loss}

    @torch.no_grad()
    def predict(self, input_ids, attention_mask):
        self.eval()
        out = self.forward(input_ids, attention_mask)
        return {"sentiment_label": torch.argmax(out["sentiment_logits"], dim=-1),
                "sentiment_point": out["sentiment_point"],
                "emotion": F.softmax(out["emotion_logits"], dim=-1)}

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        self.encoder.save_pretrained(path)
        torch.save({
            "sentiment_classifier": self.sentiment_classifier.state_dict(),
            "sentiment_regressor": self.sentiment_regressor.state_dict(),
            "emotion_head": self.emotion_head.state_dict(),
        }, os.path.join(path, "task_heads.pt"))

    @classmethod
    def from_pretrained(cls, path):
        from transformers import AutoModel
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.encoder = AutoModel.from_pretrained(path)
        hidden = model.encoder.config.hidden_size
        model.dropout = nn.Dropout(0.1)
        model.sentiment_classifier = nn.Linear(hidden, 3)
        model.sentiment_regressor = nn.Sequential(nn.Linear(hidden, 192), nn.GELU(), nn.Linear(192, 1), nn.Tanh())
        model.emotion_head = nn.Sequential(nn.Linear(hidden, 384), nn.GELU(), nn.Linear(384, 7))
        model.ce_loss = nn.CrossEntropyLoss()
        model.mse_loss = nn.MSELoss()

        ckpt = torch.load(os.path.join(path, "task_heads.pt"), map_location="cpu")
        model.sentiment_classifier.load_state_dict(ckpt["sentiment_classifier"])
        model.sentiment_regressor.load_state_dict(ckpt["sentiment_regressor"])
        model.emotion_head.load_state_dict(ckpt["emotion_head"])
        return model


class DistillationDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=192):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        enc = self.tokenizer(item["text"], max_length=self.max_length, padding="max_length",
                             truncation=True, return_tensors="pt")
        sentiment = item["sentiment"]
        emotion = item["emotion"]
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "sentiment_label": torch.tensor(LABEL2ID[sentiment["label"]], dtype=torch.long),
            "sentiment_point": torch.tensor(sentiment["point"], dtype=torch.float),
            "emotion": torch.tensor([emotion[k] for k in EMOTION_KEYS], dtype=torch.float),
        }


def evaluate_student(model, data, tokenizer, device, batch_size=32, desc=""):
    """评估学生模型"""
    dataset = DistillationDataset(data, tokenizer, max_length=192)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()

    all_preds, all_labels, all_pred_emotions, all_true_emotions = [], [], [], []
    all_pred_points, all_true_points = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            out = model(input_ids, attention_mask)
            all_preds.extend(torch.argmax(out["sentiment_logits"], dim=-1).cpu().numpy())
            all_labels.extend(batch["sentiment_label"].cpu().numpy())
            all_pred_emotions.append(F.softmax(out["emotion_logits"], dim=-1).cpu().numpy())
            all_true_emotions.append(batch["emotion"].cpu().numpy())
            all_pred_points.extend(out["sentiment_point"].cpu().numpy())
            all_true_points.extend(batch["sentiment_point"].cpu().numpy())

    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    all_pred_emotions = np.concatenate(all_pred_emotions, axis=0)
    all_true_emotions = np.concatenate(all_true_emotions, axis=0)

    return compute_task1_score(all_labels, all_preds, all_pred_emotions, all_true_emotions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=resolve_path("release_data"))
    parser.add_argument("--output_dir", default=resolve_path("outputs/student_model"))
    parser.add_argument("--base_model", default="xlm-roberta-base")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")

    # 加载数据
    train_zh = load_jsonl(os.path.join(args.data_dir, "task1", "zh_train.jsonl"))
    train_en = load_jsonl(os.path.join(args.data_dir, "task1", "en_train.jsonl"))
    dev_zh = load_jsonl(os.path.join(args.data_dir, "task1", "zh_dev.jsonl"))
    dev_en = load_jsonl(os.path.join(args.data_dir, "task1", "en_dev.jsonl"))
    train_data = train_zh + train_en  # 3124 条
    logger.info(f"训练数据: {len(train_data)} 条 (中文 {len(train_zh)} + 英文 {len(train_en)})")

    # 学生 tokenizer
    from transformers import AutoTokenizer
    student_tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    # 创建学生模型 (不需要教师)
    logger.info(f"创建精简模型: {args.base_model}")
    student = StudentModel(base_model_name=args.base_model).to(device)
    logger.info(f"模型大小: ~270MB (自包含，无需外部依赖)")

    # 数据加载器
    train_dataset = DistillationDataset(train_data, student_tokenizer, max_length=192)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)

    # 训练
    best_score = 0
    logger.info(f"开始训练 ({args.epochs} epochs, {len(train_loader)} steps/epoch)...")

    for epoch in range(args.epochs):
        student.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            sentiment_label = batch["sentiment_label"].to(device)
            sentiment_point = batch["sentiment_point"].to(device)
            emotion = batch["emotion"].to(device)

            out = student(input_ids, attention_mask, sentiment_label, sentiment_point, emotion)

            optimizer.zero_grad()
            out["loss"].backward()
            optimizer.step()
            scheduler.step()

            pbar.set_postfix(loss=f"{out['loss'].item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")

        # 验证
        zh_metrics = evaluate_student(student, dev_zh, student_tokenizer, device, desc=f"Epoch{epoch+1} ZH")
        en_metrics = evaluate_student(student, dev_en, student_tokenizer, device, desc=f"Epoch{epoch+1} EN")
        avg_score = (zh_metrics["task_score"] + en_metrics["task_score"]) / 2
        logger.info(f"Epoch {epoch+1}: ZH={zh_metrics['task_score']:.4f} F1={zh_metrics['macro_f1']:.4f} | EN={en_metrics['task_score']:.4f} F1={en_metrics['macro_f1']:.4f} | Avg={avg_score:.4f}")

        if avg_score > best_score:
            best_score = avg_score
            student.save_pretrained(args.output_dir)
            student_tokenizer.save_pretrained(args.output_dir)
            logger.info(f"  ★ 保存最佳模型 (Score: {best_score:.4f})")

    # 最终对比
    logger.info(f"\n训练完成! 最佳平均 Score: {best_score:.4f}")
    import subprocess
    size = subprocess.run(["du", "-sh", args.output_dir], capture_output=True, text=True).stdout.split()[0]
    logger.info(f"精简模型大小: {size} (自包含)")
    logger.info(f"对比: Qwen2.5-1.5B 基础模型 3GB → XLM-RoBERTa-base ~270MB (缩小 ~10x)")


if __name__ == "__main__":
    main()
