"""Import Task1 modules by temporarily prioritizing task1 on sys.path."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

TASK1_ROOT = Path(__file__).resolve().parents[2] / "task1"
TASK1_SRC = TASK1_ROOT / "src"
TASK2_ROOT = Path(__file__).resolve().parents[1]

_cache: dict[str, Any] | None = None


def _is_task1_module(module) -> bool:
    path = getattr(module, "__file__", None)
    return bool(path and str(TASK1_SRC) in path)


def _snapshot_task2_src_modules() -> dict[str, Any]:
    return {
        k: v
        for k, v in sys.modules.items()
        if k == "src" or k.startswith("src.")
    }


def _clear_task1_modules() -> None:
    for k, v in list(sys.modules.items()):
        if _is_task1_module(v):
            del sys.modules[k]


def load() -> dict[str, Any]:
    """Load Task1 exports once (safe to call from task2 code)."""
    global _cache
    if _cache is not None:
        return _cache

    saved_path = sys.path.copy()
    saved_task2_src = _snapshot_task2_src_modules()

    # Temporarily remove task2 src package so `import src.*` resolves to task1.
    for k in saved_task2_src:
        del sys.modules[k]
    _clear_task1_modules()

    sys.path = [str(TASK1_ROOT)] + [
        p for p in saved_path if p not in ("", ".", str(TASK2_ROOT))
    ]

    from src.config import (  # type: ignore
        DEFAULT_HF_MODEL,
        EMOTION_KEYS,
        SENTIMENT2ID,
        ensure_local_model,
        resolve_model_path,
    )
    from src.data import (  # type: ignore
        SentimentDataset,
        compute_sentiment_class_weights,
        load_tokenizer,
        make_weighted_sampler,
        read_jsonl,
    )
    from src.metrics import (  # type: ignore
        apply_sentiment_bias,
        compute_metrics,
        format_metrics,
        logits_to_prediction,
        tune_sentiment_bias,
    )
    from src.model import MultiTaskSentimentModel, multitask_loss  # type: ignore
    from src.train import collate_batch, evaluate_model, set_seed  # type: ignore

    _clear_task1_modules()
    sys.path = saved_path
    for k, v in saved_task2_src.items():
        sys.modules[k] = v

    _cache = {
        "DEFAULT_HF_MODEL": DEFAULT_HF_MODEL,
        "EMOTION_KEYS": EMOTION_KEYS,
        "SENTIMENT2ID": SENTIMENT2ID,
        "MultiTaskSentimentModel": MultiTaskSentimentModel,
        "SentimentDataset": SentimentDataset,
        "apply_sentiment_bias": apply_sentiment_bias,
        "collate_batch": collate_batch,
        "compute_metrics": compute_metrics,
        "compute_sentiment_class_weights": compute_sentiment_class_weights,
        "ensure_local_model": ensure_local_model,
        "evaluate_model": evaluate_model,
        "format_metrics": format_metrics,
        "load_tokenizer": load_tokenizer,
        "logits_to_prediction": logits_to_prediction,
        "make_weighted_sampler": make_weighted_sampler,
        "multitask_loss": multitask_loss,
        "read_jsonl": read_jsonl,
        "resolve_model_path": resolve_model_path,
        "set_seed": set_seed,
        "tune_sentiment_bias": tune_sentiment_bias,
    }
    return _cache


def __getattr__(name: str):
    """Allow `from src.task1_bridge import read_jsonl` etc."""
    value = load().get(name)
    if value is not None:
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "load",
    "DEFAULT_HF_MODEL",
    "EMOTION_KEYS",
    "SENTIMENT2ID",
    "MultiTaskSentimentModel",
    "SentimentDataset",
    "apply_sentiment_bias",
    "collate_batch",
    "compute_metrics",
    "compute_sentiment_class_weights",
    "ensure_local_model",
    "evaluate_model",
    "format_metrics",
    "load_tokenizer",
    "logits_to_prediction",
    "make_weighted_sampler",
    "multitask_loss",
    "read_jsonl",
    "resolve_model_path",
    "set_seed",
    "tune_sentiment_bias",
]
