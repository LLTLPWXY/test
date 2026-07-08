from dataclasses import dataclass, field
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "-BCCL-CSA-2026--main" / "release_data"
LOCAL_MODEL_DIR = PROJECT_ROOT / "models" / "xlm-roberta-large"


def resolve_model_name(model_name: str = "xlm-roberta-large") -> str:
    if LOCAL_MODEL_DIR.exists() and (LOCAL_MODEL_DIR / "config.json").exists():
        return str(LOCAL_MODEL_DIR)
    return model_name

SENTIMENT_LABELS = ["negative", "neutral", "positive"]
SENTIMENT2ID = {label: idx for idx, label in enumerate(SENTIMENT_LABELS)}
ID2SENTIMENT = {idx: label for label, idx in SENTIMENT2ID.items()}

EMOTION_KEYS = [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "sad",
    "surprised",
    "neutral",
]


@dataclass
class TrainConfig:
    model_name: str = "xlm-roberta-large"
    max_length: int = 384
    batch_size: int = 4
    eval_batch_size: int = 8
    learning_rate: float = 2e-5  # 兼容旧参数，分层 lr 优先
    encoder_lr: float = 1e-5
    head_lr: float = 5e-5
    weight_decay: float = 0.01
    num_epochs: int = 6
    warmup_ratio: float = 0.1
    sentiment_loss_weight: float = 1.5
    emotion_loss_weight: float = 3.0
    emotion_kl_weight: float = 0.7
    emotion_mse_weight: float = 0.3
    use_focal_loss: bool = False
    focal_gamma: float = 2.0
    minority_oversample_power: float = 1.0
    neutral_penalty_candidates: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)
    emotion_temperature_candidates: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5)
    seed: int = 42
    fp16: bool = True
    gradient_accumulation_steps: int = 1
    use_gradient_checkpointing: bool = False
    early_stopping_patience: int = 2
    num_workers: int = 0 if sys.platform == "win32" else 2
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    data_root: Path = field(default_factory=lambda: DATA_ROOT)
