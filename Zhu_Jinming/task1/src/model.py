"""Multi-task sentiment model for polarity, intensity, and emotion distribution."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


def mean_pooling(
    last_hidden: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden * mask, dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def mixed_pooling(
    last_hidden: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """CLS + mean average — helps long English passages."""
    cls = last_hidden[:, 0]
    mean = mean_pooling(last_hidden, attention_mask)
    return (cls + mean) / 2.0


def pool_encoder_output(
    last_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
    pooler_output: torch.Tensor | None = None,
) -> torch.Tensor:
    if pooling == "mean":
        return mean_pooling(last_hidden, attention_mask)
    if pooling == "mixed":
        return mixed_pooling(last_hidden, attention_mask)
    if pooler_output is not None:
        return pooler_output
    return last_hidden[:, 0]


def focal_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor | None = None,
    gamma: float = 2.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    ce = F.cross_entropy(
        logits,
        targets,
        weight=weight,
        reduction="none",
        label_smoothing=label_smoothing,
    )
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


def emotion_cosine_loss(
    pred: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """1 - mean cosine similarity; aligns with EMOS VSS component."""
    pred_n = F.normalize(pred.clamp(min=1e-8), p=2, dim=-1)
    target_n = F.normalize(target.clamp(min=1e-8), p=2, dim=-1)
    return 1.0 - (pred_n * target_n).sum(dim=-1).mean()


class MultiTaskSentimentModel(nn.Module):
    """Encoder + three heads: sentiment label, sentiment point, emotion distribution."""

    def __init__(
        self,
        model_name: str,
        num_sentiment_labels: int = 3,
        num_emotions: int = 7,
        dropout: float = 0.1,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        self.config = AutoConfig.from_pretrained(model_name, local_files_only=True)
        try:
            self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
            # Ensure float32: some checkpoints load as float16 and break Linear heads.
            self.encoder = self.encoder.float()
        except OSError as e:
            raise OSError(
                f"无法加载模型权重 '{model_name}'。\n"
                "常见原因：模型文件未下载完整（此前磁盘空间不足）。\n"
                "解决方法：\n"
                "  1. 清理 C 盘空间（至少 2GB）\n"
                "  2. 删除损坏缓存后重新下载：\n"
                "     rmdir /s /q \"%USERPROFILE%\\.cache\\huggingface\\hub\\models--microsoft--mdeberta-v3-base\"\n"
                "  3. 运行: set HF_ENDPOINT=https://hf-mirror.com && python download_model.py\n"
                "  4. 或换更小模型: python run_all.py --model_name bert-base-multilingual-cased\n"
                f"原始错误: {e}"
            ) from e
        hidden_size = self.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.sentiment_head = nn.Linear(hidden_size, num_sentiment_labels)
        self.point_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_emotions),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        pooler = (
            outputs.pooler_output
            if hasattr(outputs, "pooler_output")
            else None
        )
        pooled = pool_encoder_output(
            last_hidden, attention_mask, self.pooling, pooler
        )

        pooled = self.dropout(pooled.float())
        sentiment_logits = self.sentiment_head(pooled)
        sentiment_point = self.point_head(pooled).squeeze(-1)
        emotion_logits = self.emotion_head(pooled)
        emotion_probs = F.softmax(emotion_logits, dim=-1)

        return {
            "sentiment_logits": sentiment_logits,
            "sentiment_point": sentiment_point,
            "emotion_logits": emotion_logits,
            "emotion_probs": emotion_probs,
        }


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    sentiment_label: torch.Tensor,
    sentiment_point: torch.Tensor,
    emotion_target: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    loss_weights: dict[str, float] | None = None,
    focal_gamma: float = 0.0,
    label_smoothing: float = 0.0,
    emotion_cosine_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = loss_weights or {"sentiment": 2.0, "point": 0.5, "emotion": 1.0}

    if focal_gamma > 0:
        sentiment_loss = focal_cross_entropy(
            outputs["sentiment_logits"],
            sentiment_label,
            weight=class_weights,
            gamma=focal_gamma,
            label_smoothing=label_smoothing,
        )
    else:
        sentiment_loss = F.cross_entropy(
            outputs["sentiment_logits"],
            sentiment_label,
            weight=class_weights,
            label_smoothing=label_smoothing,
        )
    point_loss = F.smooth_l1_loss(outputs["sentiment_point"], sentiment_point)
    emotion_kl = F.kl_div(
        torch.log(outputs["emotion_probs"].clamp(min=1e-8)),
        emotion_target,
        reduction="batchmean",
    )
    emotion_cos = emotion_cosine_loss(outputs["emotion_probs"], emotion_target)
    emotion_loss = emotion_kl + emotion_cosine_weight * emotion_cos

    total = (
        weights["sentiment"] * sentiment_loss
        + weights["point"] * point_loss
        + weights["emotion"] * emotion_loss
    )
    details = {
        "total": float(total.detach().cpu()),
        "sentiment": float(sentiment_loss.detach().cpu()),
        "point": float(point_loss.detach().cpu()),
        "emotion": float(emotion_loss.detach().cpu()),
        "emotion_kl": float(emotion_kl.detach().cpu()),
        "emotion_cos": float(emotion_cos.detach().cpu()),
    }
    return total, details
