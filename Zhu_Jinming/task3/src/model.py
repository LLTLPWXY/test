"""Shared-encoder pair model for Task3 consistency."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .task1_bridge import load

_t1 = load()
pool_encoder_output = _t1["pool_encoder_output"]
emotion_cosine_loss = _t1["emotion_cosine_loss"]
focal_cross_entropy = _t1["focal_cross_entropy"]


class PairConsistencyModel(nn.Module):
    """Shared mDeBERTa encoder; zh/en each forward once through same heads."""

    def __init__(
        self,
        model_path: str,
        zh_pooling: str = "mean",
        en_pooling: str = "mixed",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from transformers import AutoConfig, AutoModel

        self.zh_pooling = zh_pooling
        self.en_pooling = en_pooling
        self.config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.encoder = self.encoder.float()
        hidden = self.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.sentiment_head = nn.Linear(hidden, 3)
        self.point_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 7),
        )

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pooling: str,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        pooler = outputs.pooler_output if hasattr(outputs, "pooler_output") else None
        pooled = pool_encoder_output(last_hidden, attention_mask, pooling, pooler)
        return self.dropout(pooled.float())

    def forward_side(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pooling: str,
    ) -> dict[str, torch.Tensor]:
        pooled = self.encode(input_ids, attention_mask, pooling)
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

    def forward(
        self,
        zh_input_ids: torch.Tensor,
        zh_attention_mask: torch.Tensor,
        en_input_ids: torch.Tensor,
        en_attention_mask: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        zh_out = self.forward_side(
            zh_input_ids, zh_attention_mask, self.zh_pooling
        )
        en_out = self.forward_side(
            en_input_ids, en_attention_mask, self.en_pooling
        )
        return zh_out, en_out


def merge_task1_checkpoints(
    model: PairConsistencyModel,
    zh_ckpt: Path,
    en_ckpt: Path,
    device: torch.device,
) -> None:
    """Average Task1 zh/en weights into shared Task3 model (does not modify Task1)."""
    zh_state = torch.load(zh_ckpt / "model.pt", map_location=device)
    en_state = torch.load(en_ckpt / "model.pt", map_location=device)
    merged = {}
    for key in zh_state:
        if key in en_state and zh_state[key].shape == en_state[key].shape:
            merged[key] = (zh_state[key].float() + en_state[key].float()) / 2.0
        else:
            merged[key] = zh_state[key]
    model.load_state_dict(merged, strict=False)


def side_supervised_loss(
    outputs: dict[str, torch.Tensor],
    sentiment_label: torch.Tensor,
    sentiment_point: torch.Tensor,
    emotion_target: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    sentiment_loss = focal_cross_entropy(
        outputs["sentiment_logits"],
        sentiment_label,
        weight=class_weights,
        gamma=1.5,
    )
    point_loss = F.smooth_l1_loss(outputs["sentiment_point"], sentiment_point)
    emotion_kl = F.kl_div(
        torch.log(outputs["emotion_probs"].clamp(min=1e-8)),
        emotion_target,
        reduction="batchmean",
    )
    emotion_cos = emotion_cosine_loss(outputs["emotion_probs"], emotion_target)
    emotion_loss = emotion_kl + 0.3 * emotion_cos
    return sentiment_loss + 0.5 * point_loss + emotion_loss


def pair_consistency_loss(
    zh_out: dict[str, torch.Tensor],
    en_out: dict[str, torch.Tensor],
    loss_weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    w = loss_weights
    zh_probs = F.softmax(zh_out["sentiment_logits"], dim=-1)
    en_probs = F.softmax(en_out["sentiment_logits"], dim=-1)
    sentiment_soft = (
        F.kl_div(
            torch.log(zh_probs.clamp(min=1e-8)),
            en_probs,
            reduction="batchmean",
        )
        + F.kl_div(
            torch.log(en_probs.clamp(min=1e-8)),
            zh_probs,
            reduction="batchmean",
        )
    ) / 2.0
    emotion_cross = emotion_cosine_loss(
        zh_out["emotion_probs"], en_out["emotion_probs"]
    ) + F.kl_div(
        torch.log(zh_out["emotion_probs"].clamp(min=1e-8)),
        en_out["emotion_probs"],
        reduction="batchmean",
    )
    total = w.get("sentiment_soft", 0.5) * sentiment_soft + w.get(
        "emotion_cross", 0.8
    ) * emotion_cross
    return total, {
        "sentiment_soft": float(sentiment_soft.detach()),
        "emotion_cross": float(emotion_cross.detach()),
        "total_consistency": float(total.detach()),
    }


def pair_total_loss(
    zh_out,
    en_out,
    batch,
    zh_class_weights,
    en_class_weights,
    loss_weights,
) -> tuple[torch.Tensor, dict[str, float]]:
    zh_task = side_supervised_loss(
        zh_out,
        batch["zh_sentiment_label"],
        batch["zh_sentiment_point"],
        batch["zh_emotion"],
        zh_class_weights,
    )
    en_task = side_supervised_loss(
        en_out,
        batch["en_sentiment_label"],
        batch["en_sentiment_point"],
        batch["en_emotion"],
        en_class_weights,
    )
    cons, cons_details = pair_consistency_loss(zh_out, en_out, loss_weights)
    total = (
        loss_weights.get("zh", 1.0) * zh_task
        + loss_weights.get("en", 1.0) * en_task
        + cons
    )
    details = {
        "total": float(total.detach()),
        "zh_task": float(zh_task.detach()),
        "en_task": float(en_task.detach()),
        **cons_details,
    }
    return total, details
