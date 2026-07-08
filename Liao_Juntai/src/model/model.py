"""
模型模块
基于 Qwen2.5 + QLoRA 的多任务情感分析模型

架构:
  Qwen2.5-7B (4-bit QLoRA) -> last_token_hidden_state
    |-- sentiment_classifier: Linear(hidden, 3)  -> 3-class sentiment
    |-- sentiment_regressor: Linear(hidden, 1)   -> sentiment point
    |-- emotion_head: Linear(hidden, 7)          -> emotion distribution (softmax)

损失函数:
  Total Loss = a*CE(sentiment_label) + b*MSE(sentiment_point) + g*KL(emotion)

国内用户请设置环境变量:
  export HF_ENDPOINT=https://hf-mirror.com
"""

import os

# 国内用户自动使用 HF 镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# 默认将 HuggingFace 缓存放在项目根目录（跨平台）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DEFAULT_HF_CACHE = os.path.join(_PROJECT_ROOT, ".hf-cache")
os.environ.setdefault("HF_HOME", _DEFAULT_HF_CACHE)
os.environ.setdefault("HF_HUB_CACHE", _DEFAULT_HF_CACHE)

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple


@dataclass
class SentimentModelConfig:
    """模型配置"""
    # 基础模型
    base_model_name: str = "Qwen/Qwen2.5-3B"
    # 可选: "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-1.5B", "google/mt5-large"

    # QLoRA 配置
    use_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # LoRA 配置
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )

    # 任务头配置
    hidden_size: int = None  # 自动从 base model config 获取
    num_sentiment_classes: int = 3
    num_emotion_dims: int = 7

    # 损失权重
    alpha_sentiment: float = 1.0   # 情感分类损失权重
    beta_point: float = 0.5        # 情感强度回归损失权重
    gamma_emotion: float = 1.0     # 情绪分布损失权重
    use_class_weights: bool = True  # 使用类别权重缓解不均衡

    # 其他
    max_length: int = 256
    dropout: float = 0.1


class MultiTaskHead(nn.Module):
    """多任务输出头"""

    def __init__(self, hidden_size: int, num_classes: int = 3, num_emotions: int = 7, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # 情感极性分类头 (3 类)
        self.sentiment_classifier = nn.Linear(hidden_size, num_classes)

        # 情感强度回归头 (point 值)
        self.sentiment_regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 1),
            nn.Tanh(),  # 输出范围 [-1, 1]
        )

        # 情绪分布头 (7 维，softmax 归一化)
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_emotions),
        )

    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            hidden_states: (batch_size, hidden_size)

        Returns:
            {
                "sentiment_logits": (batch_size, 3),
                "sentiment_point": (batch_size, 1),
                "emotion_logits": (batch_size, 7),
            }
        """
        h = self.dropout(hidden_states)

        sentiment_logits = self.sentiment_classifier(h)
        sentiment_point = self.sentiment_regressor(h)
        emotion_logits = self.emotion_head(h)

        return {
            "sentiment_logits": sentiment_logits,
            "sentiment_point": sentiment_point.squeeze(-1),  # (batch_size,)
            "emotion_logits": emotion_logits,                # (batch_size, 7)
        }


class SentimentModel(nn.Module):
    """
    QLoRA + 多任务分类头的完整模型
    """

    def __init__(self, config: SentimentModelConfig, checkpoint_dir: Optional[str] = None):
        super().__init__()
        self.config = config

        # 加载 4-bit 量化基础模型
        if config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type=config.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
            )
            self.base_model = AutoModelForCausalLM.from_pretrained(
                config.base_model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            # 准备 k-bit 训练
            self.base_model = prepare_model_for_kbit_training(self.base_model)
        else:
            self.base_model = AutoModelForCausalLM.from_pretrained(
                config.base_model_name,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )

        # 配置 LoRA：从 checkpoint 恢复，或新建 LoRA 适配器
        adapter_config_path = (
            os.path.join(checkpoint_dir, "adapter_config.json")
            if checkpoint_dir
            else None
        )
        if adapter_config_path and os.path.exists(adapter_config_path):
            from peft import PeftModel
            self.base_model = PeftModel.from_pretrained(self.base_model, checkpoint_dir)
        else:
            lora_config = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=list(config.lora_target_modules),
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )
            self.base_model = get_peft_model(self.base_model, lora_config)

        # 获取 hidden_size（自动从 base model config）
        hidden_size = config.hidden_size or self.base_model.config.hidden_size

        # 多任务头使用 float32，避免与 bfloat16 主干产生 dtype 冲突
        base_device = next(self.base_model.parameters()).device

        self.task_head = MultiTaskHead(
            hidden_size=hidden_size,
            num_classes=config.num_sentiment_classes,
            num_emotions=config.num_emotion_dims,
            dropout=config.dropout,
        ).to(device=base_device, dtype=torch.float32)

        # 损失函数
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
        self.kl_loss = nn.KLDivLoss(reduction="batchmean")

        # 类别权重（用于处理数据不均衡）
        self.class_weights = None
        if config.use_class_weights:
            # 基于训练集分布: neutral:69.5%, positive:15.6%, negative:14.9%
            self.class_weights = torch.tensor([1.0 / 0.149, 1.0 / 0.695, 1.0 / 0.156])
            self.class_weights = self.class_weights / self.class_weights.sum() * 3.0

    def get_hidden_states(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        获取句子级别表示（取最后一个非 padding token 的 hidden state）

        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)

        Returns:
            hidden_states: (batch_size, hidden_size)
        """
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        # 获取最后一层 hidden states
        last_hidden = outputs.hidden_states[-1]  # (batch_size, seq_len, hidden_size)

        # 取每个序列最后一个非 padding token 的隐藏状态
        sequence_lengths = attention_mask.sum(dim=1) - 1  # (batch_size,)
        batch_indices = torch.arange(last_hidden.size(0), device=last_hidden.device)
        last_token_hidden = last_hidden[batch_indices, sequence_lengths]  # (batch_size, hidden_size)

        return last_token_hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentiment_label: Optional[torch.Tensor] = None,
        sentiment_point: Optional[torch.Tensor] = None,
        emotion: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)
            sentiment_label: (batch_size,) - 分类标签 (0,1,2)
            sentiment_point: (batch_size,) - 情感强度 [-1, 1]
            emotion: (batch_size, 7) - 情绪分布

        Returns:
            包含 logits, predictions 和 losses 的字典
        """
        hidden_states = self.get_hidden_states(input_ids, attention_mask).float()
        outputs = self.task_head(hidden_states)

        # 计算损失
        loss = None
        loss_dict = {}

        if sentiment_label is not None and sentiment_point is not None and emotion is not None:
            # 情感分类损失（使用类别权重）
            if self.class_weights is not None:
                weights = self.class_weights.to(
                    device=sentiment_label.device, dtype=outputs["sentiment_logits"].dtype
                )
                loss_ce = F.cross_entropy(
                    outputs["sentiment_logits"], sentiment_label, weight=weights
                )
            else:
                loss_ce = self.ce_loss(outputs["sentiment_logits"], sentiment_label)

            # 情感强度回归损失
            loss_mse = self.mse_loss(outputs["sentiment_point"], sentiment_point)

            # 情绪分布 KL 散度损失
            # 预测需要 log_softmax, 目标需要 softmax
            pred_log_prob = F.log_softmax(outputs["emotion_logits"], dim=-1)
            loss_kl = self.kl_loss(pred_log_prob, emotion)

            # 总损失
            loss = (
                self.config.alpha_sentiment * loss_ce
                + self.config.beta_point * loss_mse
                + self.config.gamma_emotion * loss_kl
            )

            loss_dict = {
                "loss_ce": loss_ce.item(),
                "loss_mse": loss_mse.item(),
                "loss_kl": loss_kl.item(),
                "loss_total": loss.item(),
            }

        return {
            "sentiment_logits": outputs["sentiment_logits"],
            "sentiment_point": outputs["sentiment_point"],
            "emotion_logits": outputs["emotion_logits"],
            "loss": loss,
            "loss_dict": loss_dict,
        }

    @torch.no_grad()
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        推理模式，返回预测结果

        Returns:
            {
                "sentiment_label": (batch_size,) - 0,1,2
                "sentiment_point": (batch_size,) - float
                "emotion": (batch_size, 7) - softmax 归一化概率
            }
        """
        self.eval()
        outputs = self.forward(input_ids, attention_mask)

        sentiment_label = torch.argmax(outputs["sentiment_logits"], dim=-1)
        emotion_probs = F.softmax(outputs["emotion_logits"], dim=-1)

        return {
            "sentiment_label": sentiment_label,
            "sentiment_point": outputs["sentiment_point"],
            "emotion": emotion_probs,
            "sentiment_logits": outputs["sentiment_logits"],
        }

    def get_trainable_params(self) -> int:
        """获取可训练参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        """获取总参数数量"""
        return sum(p.numel() for p in self.parameters())


def create_model(
    base_model_name: str = "Qwen/Qwen2.5-7B",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    use_4bit: bool = True,
    max_length: int = 256,
) -> SentimentModel:
    """
    创建模型的便捷函数

    Args:
        base_model_name: 基础模型名称
        lora_r: LoRA rank
        lora_alpha: LoRA alpha
        lora_dropout: LoRA dropout
        use_4bit: 是否使用 4-bit 量化
        max_length: 最大输入长度

    Returns:
        SentimentModel 实例
    """
    config = SentimentModelConfig(
        base_model_name=base_model_name,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        use_4bit=use_4bit,
        max_length=max_length,
    )
    return SentimentModel(config)


def load_tokenizer(model_name: str = "Qwen/Qwen2.5-7B") -> AutoTokenizer:
    """加载 tokenizer"""
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    # Qwen2.5 tokenizer 可能没有 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer
