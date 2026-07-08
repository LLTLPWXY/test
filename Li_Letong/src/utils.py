import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_cuda() -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def print_device_info(device: torch.device) -> None:
    if device.type == "cuda":
        idx = device.index or 0
        name = torch.cuda.get_device_name(idx)
        mem_gb = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
        print(f"Device: CUDA ({name}, {mem_gb:.1f} GB)")
    else:
        print("Device: CPU  *** WARNING: GPU not detected, training will be very slow ***")
        print("  Check: .venv\\Scripts\\python.exe -c \"import torch; print(torch.cuda.is_available())\"")


def compute_class_weights(records: list[dict], device: torch.device) -> torch.Tensor:
    from .config import SENTIMENT2ID

    counts = np.zeros(3, dtype=np.float32)
    for item in records:
        counts[SENTIMENT2ID[item["sentiment"]["label"]]] += 1
    weights = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_weighted_sampler(records: list[dict], oversample_power: float = 1.5) -> WeightedRandomSampler:
    """过采样 positive/negative；power>1 时进一步压低 neutral 采样频率。"""
    from .config import SENTIMENT2ID

    counts = np.zeros(3, dtype=np.float64)
    for item in records:
        counts[SENTIMENT2ID[item["sentiment"]["label"]]] += 1
    inv_freq = counts.sum() / (3.0 * np.maximum(counts, 1.0))
    class_weights = inv_freq ** oversample_power
    sample_weights = [float(class_weights[SENTIMENT2ID[r["sentiment"]["label"]]]) for r in records]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def resolve_heads_path(ckpt_dir: Path) -> Path | None:
    """兼容 heads.pt 与对外交付用的 task_heads.pt。"""
    for name in ("task_heads.pt", "heads.pt"):
        path = ckpt_dir / name
        if path.exists():
            return path
    return None


def save_checkpoint(
    model,
    tokenizer,
    output_dir: Path,
    tag: str = "best",
    inference_config: dict | None = None,
) -> None:
    ckpt_dir = output_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    payload = {
        "sentiment_head": model.sentiment_head.state_dict(),
        "emotion_head": model.emotion_head.state_dict(),
    }
    if inference_config is not None:
        payload["inference"] = inference_config
    torch.save(payload, ckpt_dir / "heads.pt")
    torch.save(payload, ckpt_dir / "task_heads.pt")


def load_inference_config(ckpt_dir: Path) -> dict[str, float]:
    heads_path = resolve_heads_path(ckpt_dir)
    if heads_path is None:
        return {"neutral_penalty": 0.0, "emotion_temperature": 1.0}
    heads = torch.load(heads_path, map_location="cpu", weights_only=True)
    inference = heads.get("inference", {})
    return {
        "neutral_penalty": float(inference.get("neutral_penalty", 0.0)),
        "emotion_temperature": float(inference.get("emotion_temperature", 1.0)),
    }


def load_checkpoint(model, ckpt_dir: Path, device: torch.device, train_mode: bool = False) -> None:
    from transformers import AutoModel

    model.encoder = AutoModel.from_pretrained(ckpt_dir)
    heads_path = resolve_heads_path(ckpt_dir)
    if heads_path is None:
        raise FileNotFoundError(f"Missing heads file in {ckpt_dir} (expected task_heads.pt or heads.pt)")
    heads = torch.load(heads_path, map_location=device, weights_only=True)
    model.sentiment_head.load_state_dict(heads["sentiment_head"])
    model.emotion_head.load_state_dict(heads["emotion_head"])
    model.to(device)
    if train_mode:
        model.train()
    else:
        model.eval()
