import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class DualHeadXLMRoberta(nn.Module):
    """XLM-RoBERTa-large with sentiment (3-class) and emotion (7-dim) heads."""

    def __init__(self, model_name: str = "xlm-roberta-large", num_sentiment: int = 3, num_emotion: int = 7):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        try:
            self.encoder = AutoModel.from_pretrained(model_name, attn_implementation="sdpa")
        except (ValueError, ImportError, OSError):
            self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.config.hidden_size
        self.dropout = nn.Dropout(self.config.hidden_dropout_prob)
        self.sentiment_head = nn.Linear(hidden_size, num_sentiment)
        self.emotion_head = nn.Linear(hidden_size, num_emotion)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled = self.dropout(outputs.last_hidden_state[:, 0])
        sentiment_logits = self.sentiment_head(pooled)
        emotion_logits = self.emotion_head(pooled)
        emotion_probs = F.softmax(emotion_logits, dim=-1)
        return {
            "sentiment_logits": sentiment_logits,
            "emotion_logits": emotion_logits,
            "emotion_probs": emotion_probs,
        }


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, weight=alpha, reduction="none")
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


def compute_loss(
    outputs: dict,
    sentiment_labels: torch.Tensor,
    emotion_targets: torch.Tensor,
    sentiment_weight: float = 1.0,
    emotion_weight: float = 2.0,
    emotion_kl_weight: float = 0.7,
    emotion_mse_weight: float = 0.3,
    class_weights: torch.Tensor | None = None,
    use_focal_loss: bool = True,
    focal_gamma: float = 2.0,
) -> dict[str, torch.Tensor]:
    if use_focal_loss:
        sentiment_loss = focal_loss(
            outputs["sentiment_logits"],
            sentiment_labels,
            alpha=class_weights,
            gamma=focal_gamma,
        )
    else:
        sentiment_loss = F.cross_entropy(
            outputs["sentiment_logits"],
            sentiment_labels,
            weight=class_weights,
        )
    log_probs = F.log_softmax(outputs["emotion_logits"], dim=-1)
    kl_loss = F.kl_div(log_probs, emotion_targets, reduction="batchmean")
    mse_loss = F.mse_loss(outputs["emotion_probs"], emotion_targets)
    emotion_loss = emotion_kl_weight * kl_loss + emotion_mse_weight * mse_loss
    total_loss = sentiment_weight * sentiment_loss + emotion_weight * emotion_loss
    return {
        "loss": total_loss,
        "sentiment_loss": sentiment_loss,
        "emotion_loss": emotion_loss,
    }
