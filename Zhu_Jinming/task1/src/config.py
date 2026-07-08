"""Task1 configuration for BCCL-CSA monolingual sentiment analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "release_data" / "task1"
OUTPUT_DIR = PROJECT_ROOT / "task1" / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_HF_MODEL = "microsoft/mdeberta-v3-base"

SENTIMENT_LABELS = ["positive", "neutral", "negative"]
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
EMOTION_KEYS_6 = [k for k in EMOTION_KEYS if k != "neutral"]

# Official scoring weights (Chinese / English each computed separately).
OFFICIAL_SCORE_WEIGHTS = {
    "macro_f1": 0.5,
    "emos": 0.3,
    "accuracy": 0.2,
}

# User-described sub-score for quick diagnostics.
SUBSCORE_WEIGHTS = {
    "acc_pol": 0.4,
    "f1_emo": 0.6,
}

# Per-language training presets (zh: minority-boost; en: stability-first).
LANG_PRESETS: dict[str, dict] = {
    "zh": {
        "max_length": 128,
        "pooling": "mean",
        "focal_gamma": 2.0,
        "use_weighted_sampler": True,
        "head_learning_rate": 1e-4,
        "loss_weights": {"sentiment": 2.0, "point": 0.5, "emotion": 1.0},
        "label_smoothing": 0.0,
        "emotion_cosine_weight": 0.3,
        "num_epochs": 12,
        "early_stopping_patience": 5,
        "gradient_accumulation_steps": 2,
    },
    "en": {
        "max_length": 320,
        "pooling": "mixed",
        "focal_gamma": 0.0,
        "use_weighted_sampler": False,
        "head_learning_rate": 5e-5,
        "loss_weights": {"sentiment": 1.5, "point": 0.5, "emotion": 1.2},
        "label_smoothing": 0.08,
        "emotion_cosine_weight": 0.5,
        "num_epochs": 15,
        "early_stopping_patience": 4,
        "gradient_accumulation_steps": 4,
    },
}


def local_model_dir(hf_repo_id: str) -> Path:
    """Map HF repo id to a folder under project models/, e.g. models/microsoft--mdeberta-v3-base."""
    return MODELS_DIR / hf_repo_id.replace("/", "--")


def resolve_model_path(model_name: str) -> str:
    """Prefer locally downloaded model under project models/ directory."""
    path = Path(model_name)
    if path.is_dir() and (path / "config.json").exists():
        return str(path)

    local = local_model_dir(model_name)
    if (local / "config.json").exists():
        return str(local)

    # Also accept files placed directly under models/ (e.g. manual download)
    if (MODELS_DIR / "config.json").exists():
        return str(MODELS_DIR)

    return model_name


def is_local_model_ready(model_name: str) -> bool:
    """Check whether model weights exist under project models/."""
    path = Path(resolve_model_path(model_name))
    if not path.is_dir() or not (path / "config.json").exists():
        return False
    weight_files = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin"))
    # Exclude generator / auxiliary weights
    weight_files = [f for f in weight_files if "generator" not in f.name.lower()]
    return any(f.stat().st_size > 1_000_000 for f in weight_files)


def ensure_local_model(model_name: str) -> str:
    """Require local model for training; avoid silent HuggingFace timeouts."""
    if is_local_model_ready(model_name):
        return resolve_model_path(model_name)

    local = local_model_dir(model_name)
    raise FileNotFoundError(
        f"本地模型未就绪: {local}\n\n"
        "训练需要先下载模型到项目目录（只需做一次，需联网）：\n"
        "  cd task1\n"
        "  set HF_ENDPOINT=https://hf-mirror.com\n"
        "  python download_model.py\n\n"
        "下载完成后再运行:\n"
        "  python run_all.py\n\n"
        "若无法联网，请用离线基线:\n"
        "  python baseline.py --lang both --predict"
    )


@dataclass
class TrainConfig:
    lang: str = "zh"
    model_name: str = DEFAULT_HF_MODEL
    max_length: int = 256
    batch_size: int = 8
    eval_batch_size: int = 16
    learning_rate: float = 2e-5
    head_learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_epochs: int = 12
    warmup_ratio: float = 0.1
    seed: int = 42
    loss_weights: dict[str, float] = field(
        default_factory=lambda: {
            # Macro-F1(label) is 50% of official score — prioritize polarity.
            "sentiment": 2.0,
            "point": 0.5,
            "emotion": 1.0,
        }
    )
    output_dir: Path = field(default_factory=lambda: OUTPUT_DIR)
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    use_class_weights: bool = True
    use_weighted_sampler: bool = True
    focal_gamma: float = 2.0
    pooling: str = "mean"
    label_smoothing: float = 0.0
    emotion_cosine_weight: float = 0.3
    early_stopping_patience: int = 5
    gradient_accumulation_steps: int = 2

    def effective_max_length(self) -> int:
        preset = LANG_PRESETS.get(self.lang, {})
        return preset.get("max_length", self.max_length)

    @classmethod
    def for_lang(
        cls,
        lang: str,
        model_name: str = DEFAULT_HF_MODEL,
        **overrides,
    ) -> "TrainConfig":
        """Build a language-tuned config (zh: focal+sampler; en: conservative)."""
        preset = LANG_PRESETS.get(lang, {})
        fields = {
            "lang": lang,
            "model_name": model_name,
            "max_length": preset.get("max_length", 256),
            "pooling": preset.get("pooling", "mean"),
            "focal_gamma": preset.get("focal_gamma", 0.0),
            "use_weighted_sampler": preset.get("use_weighted_sampler", False),
            "head_learning_rate": preset.get("head_learning_rate", 1e-4),
            "loss_weights": dict(
                preset.get(
                    "loss_weights",
                    {"sentiment": 2.0, "point": 0.5, "emotion": 1.0},
                )
            ),
            "label_smoothing": preset.get("label_smoothing", 0.0),
            "emotion_cosine_weight": preset.get("emotion_cosine_weight", 0.3),
            "num_epochs": preset.get("num_epochs", 12),
            "early_stopping_patience": preset.get("early_stopping_patience", 5),
            "gradient_accumulation_steps": preset.get(
                "gradient_accumulation_steps", 2
            ),
        }
        fields.update(overrides)
        return cls(**fields)

    def train_file(self) -> Path:
        return self.data_dir / f"{self.lang}_train.jsonl"

    def dev_file(self) -> Path:
        return self.data_dir / f"{self.lang}_dev.jsonl"

    def test_file(self) -> Path:
        return self.data_dir / f"{self.lang}_test_public.jsonl"

    def checkpoint_dir(self) -> Path:
        return self.output_dir / f"{self.lang}_best"

    def resolved_model(self) -> str:
        return resolve_model_path(self.model_name)
