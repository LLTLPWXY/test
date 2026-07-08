"""Task3 configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "release_data" / "task3"
TASK1_DATA_DIR = PROJECT_ROOT / "release_data" / "task1"
OUTPUT_DIR = PROJECT_ROOT / "task3" / "outputs"
TASK1_OUTPUT_DIR = PROJECT_ROOT / "task1" / "outputs"
SUBMISSIONS_DIR = OUTPUT_DIR / "submissions"

DEFAULT_HF_MODEL = "microsoft/mdeberta-v3-base"

# Task3 official score weights (评分细则 §6).
TASK3_SCORE_WEIGHTS = {
    "label_consistency": 0.4,
    "emos_cross": 0.3,
    "correctness_anchor": 0.3,
}

LANG_PRESETS = {
    "zh": {"max_length": 128, "pooling": "mean"},
    "en": {"max_length": 320, "pooling": "mixed"},
}


@dataclass
class Task3Config:
    model_name: str = DEFAULT_HF_MODEL
    batch_size: int = 4
    eval_batch_size: int = 8
    learning_rate: float = 2e-5
    head_learning_rate: float = 5e-5
    weight_decay: float = 0.01
    num_epochs: int = 10
    warmup_ratio: float = 0.1
    seed: int = 42
    pooling: str = "mean"
    early_stopping_patience: int = 4
    gradient_accumulation_steps: int = 2
    init_from_task1: bool = True
    fuse_predictions: bool = True
    loss_weights: dict[str, float] = field(
        default_factory=lambda: {
            "zh": 1.0,
            "en": 1.0,
            "emotion_cross": 0.8,
            "sentiment_soft": 0.5,
        }
    )
    output_dir: Path = field(default_factory=lambda: OUTPUT_DIR)
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    pair_data_dir: Path = field(default_factory=lambda: TASK1_DATA_DIR)

    def zh_max_length(self) -> int:
        return LANG_PRESETS["zh"]["max_length"]

    def en_max_length(self) -> int:
        return LANG_PRESETS["en"]["max_length"]

    def test_pairs_file(self) -> Path:
        return self.data_dir / "test_pairs_public.jsonl"

    def train_pairs_source(self) -> tuple[Path, Path]:
        return (
            self.pair_data_dir / "zh_train.jsonl",
            self.pair_data_dir / "en_train.jsonl",
        )

    def dev_pairs_source(self) -> tuple[Path, Path]:
        return (
            self.pair_data_dir / "zh_dev.jsonl",
            self.pair_data_dir / "en_dev.jsonl",
        )

    def checkpoint_dir(self) -> Path:
        return self.output_dir / "pair_best"

    def task1_zh_checkpoint(self) -> Path:
        return TASK1_OUTPUT_DIR / "zh_best"

    def task1_en_checkpoint(self) -> Path:
        return TASK1_OUTPUT_DIR / "en_best"
