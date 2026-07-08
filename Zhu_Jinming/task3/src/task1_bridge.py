"""Import Task1 modules without overwriting task1/task2 code."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

TASK1_ROOT = Path(__file__).resolve().parents[2] / "task1"
TASK1_SRC = TASK1_ROOT / "src"
TASK3_ROOT = Path(__file__).resolve().parents[1]

_cache: dict[str, Any] | None = None


def _snapshot_task3_src_modules() -> dict[str, Any]:
    return {
        k: v
        for k, v in sys.modules.items()
        if k == "src" or k.startswith("src.")
        if getattr(v, "__file__", None) and str(TASK3_ROOT) in v.__file__
    }


def _clear_task1_modules() -> None:
    for k, v in list(sys.modules.items()):
        path = getattr(v, "__file__", None)
        if path and str(TASK1_SRC) in path:
            del sys.modules[k]


def load() -> dict[str, Any]:
    global _cache
    if _cache is not None:
        return _cache

    saved_path = sys.path.copy()
    saved_task3 = _snapshot_task3_src_modules()
    for k in saved_task3:
        if k != "src.task1_bridge":
            del sys.modules[k]
    _clear_task1_modules()

    sys.path = [str(TASK1_ROOT)] + [
        p for p in saved_path if p not in ("", ".", str(TASK3_ROOT))
    ]

    from src.config import (  # type: ignore
        DEFAULT_HF_MODEL,
        EMOTION_KEYS,
        ID2SENTIMENT,
        LANG_PRESETS,
        SENTIMENT2ID,
        SENTIMENT_LABELS,
        ensure_local_model,
    )
    from src.data import load_tokenizer, read_jsonl  # type: ignore
    from src.metrics import emotion_vector_to_dict, logits_to_prediction  # type: ignore
    from src.model import (  # type: ignore
        MultiTaskSentimentModel,
        emotion_cosine_loss,
        focal_cross_entropy,
        multitask_loss,
        pool_encoder_output,
    )

    _clear_task1_modules()
    sys.path = saved_path
    for k, v in saved_task3.items():
        sys.modules[k] = v

    _cache = {
        "DEFAULT_HF_MODEL": DEFAULT_HF_MODEL,
        "EMOTION_KEYS": EMOTION_KEYS,
        "ID2SENTIMENT": ID2SENTIMENT,
        "LANG_PRESETS": LANG_PRESETS,
        "SENTIMENT2ID": SENTIMENT2ID,
        "SENTIMENT_LABELS": SENTIMENT_LABELS,
        "MultiTaskSentimentModel": MultiTaskSentimentModel,
        "emotion_cosine_loss": emotion_cosine_loss,
        "emotion_vector_to_dict": emotion_vector_to_dict,
        "ensure_local_model": ensure_local_model,
        "focal_cross_entropy": focal_cross_entropy,
        "load_tokenizer": load_tokenizer,
        "logits_to_prediction": logits_to_prediction,
        "multitask_loss": multitask_loss,
        "pool_encoder_output": pool_encoder_output,
        "read_jsonl": read_jsonl,
    }
    return _cache


def __getattr__(name: str):
    value = load().get(name)
    if value is not None:
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
