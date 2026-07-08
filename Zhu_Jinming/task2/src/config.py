"""Task2 configuration for cross-lingual zero-shot transfer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "release_data" / "task2"
OUTPUT_DIR = PROJECT_ROOT / "task2" / "outputs"
TASK1_OUTPUT_DIR = PROJECT_ROOT / "task1" / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_HF_MODEL = "microsoft/mdeberta-v3-base"

# Mirror Task1 language presets (source-lang training settings).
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

DIRECTIONS = {
    "zh2en": {"train_lang": "zh", "test_lang": "en"},
    "en2zh": {"train_lang": "en", "test_lang": "zh"},
}


def ensure_local_model(model_name: str) -> str:
    """Delegate to Task1 model path resolution."""
    from .task1_bridge import load

    return load()["ensure_local_model"](model_name)


@dataclass
class Task2Config:
    """Zero-shot transfer: train/validate on source lang, test on target lang."""

    direction: str = "zh2en"
    model_name: str = DEFAULT_HF_MODEL
    batch_size: int = 8
    eval_batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 42
    output_dir: Path = field(default_factory=lambda: OUTPUT_DIR)
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    init_checkpoint: Path | None = None
    eval_target_dev: bool = True

    max_length: int = 256
    head_learning_rate: float = 1e-4
    num_epochs: int = 12
    loss_weights: dict[str, float] = field(default_factory=dict)
    use_class_weights: bool = True
    use_weighted_sampler: bool = True
    focal_gamma: float = 0.0
    pooling: str = "mean"
    label_smoothing: float = 0.0
    emotion_cosine_weight: float = 0.3
    early_stopping_patience: int = 5
    gradient_accumulation_steps: int = 2

    @property
    def train_lang(self) -> str:
        return DIRECTIONS[self.direction]["train_lang"]

    @property
    def test_lang(self) -> str:
        return DIRECTIONS[self.direction]["test_lang"]

    def train_max_length(self) -> int:
        preset = LANG_PRESETS.get(self.train_lang, {})
        return preset.get("max_length", self.max_length)

    def test_max_length(self) -> int:
        preset = LANG_PRESETS.get(self.test_lang, {})
        return preset.get("max_length", self.max_length)

    def train_file(self) -> Path:
        return self.data_dir / f"train_{self.train_lang}.jsonl"

    def dev_file(self) -> Path:
        return self.data_dir / f"dev_{self.train_lang}.jsonl"

    def target_dev_file(self) -> Path:
        return self.data_dir / f"dev_{self.test_lang}.jsonl"

    def test_file(self) -> Path:
        return self.data_dir / f"test_{self.test_lang}_public.jsonl"

    def checkpoint_dir(self) -> Path:
        return self.output_dir / f"{self.direction}_best"

    @classmethod
    def for_direction(
        cls,
        direction: str,
        model_name: str = DEFAULT_HF_MODEL,
        init_checkpoint: Path | str | None = None,
        **overrides,
    ) -> "Task2Config":
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {list(DIRECTIONS)}")

        train_lang = DIRECTIONS[direction]["train_lang"]
        preset = LANG_PRESETS.get(train_lang, {})
        fields = {
            "direction": direction,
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
        if init_checkpoint is None:
            default_ckpt = TASK1_OUTPUT_DIR / f"{train_lang}_best"
            if default_ckpt.exists():
                fields["init_checkpoint"] = default_ckpt
        else:
            fields["init_checkpoint"] = (
                Path(init_checkpoint) if init_checkpoint else None
            )
        fields.update(overrides)
        return cls(**fields)
