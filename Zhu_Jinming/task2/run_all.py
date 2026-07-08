#!/usr/bin/env python
"""
Task2 一键运行：跨语言零样本迁移

  1. 检查预训练模型
  2. 训练 zh2en + en2zh（默认从 Task1 checkpoint 热启动）
  3. 生成测试集预测
  4. 汇总提交文件到 submissions/

用法：
  cd task2
  python run_all.py

  # 只预测（已有 checkpoint）
  python run_all.py --skip_train

  # 不从 Task1 初始化，完全在 Task2 数据上训练
  python run_all.py --no_init
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TASK1_DIR = PROJECT_ROOT / "task1"
MODELS_DIR = PROJECT_ROOT / "models"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"

from src.config import OUTPUT_DIR, Task2Config  # noqa: E402
from src.predict import predict_direction  # noqa: E402
from src.task1_bridge import load  # noqa: E402
from src.train import train  # noqa: E402

_t1 = load()
ensure_local_model = _t1["ensure_local_model"]
format_metrics = _t1["format_metrics"]


def log(msg: str) -> None:
    print(msg, flush=True)


def model_ready() -> bool:
    if not (MODELS_DIR / "config.json").exists():
        return False
    weights = list(MODELS_DIR.glob("pytorch_model*.bin")) + list(
        MODELS_DIR.glob("*.safetensors")
    )
    weights = [w for w in weights if "generator" not in w.name.lower()]
    return any(w.stat().st_size > 1_000_000 for w in weights)


def ensure_model() -> None:
    if model_ready():
        log(f"[OK] 预训练模型: {MODELS_DIR}")
        return
    raise FileNotFoundError(
        f"未找到预训练模型: {MODELS_DIR}\n"
        "请先下载：\n"
        "  cd ../task1 && python download_model.py"
    )


def evaluate_direction(
    config: Task2Config,
    split: str,
    checkpoint_dir: Path | None = None,
) -> None:
    from src.evaluate import load_model
    import torch
    from torch.utils.data import DataLoader

    read_jsonl = _t1["read_jsonl"]
    evaluate_model = _t1["evaluate_model"]
    apply_sentiment_bias = _t1["apply_sentiment_bias"]
    compute_metrics = _t1["compute_metrics"]
    collate_batch = _t1["collate_batch"]
    SentimentDataset = _t1["SentimentDataset"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = checkpoint_dir or config.checkpoint_dir()
    model, tokenizer, meta = load_model(ckpt, device)

    if split == "source_dev":
        records = read_jsonl(config.dev_file())
        max_len = meta.get("train_max_length", config.train_max_length())
        title = f"source dev ({config.train_lang})"
    else:
        records = read_jsonl(config.target_dev_file())
        max_len = meta.get("test_max_length", config.test_max_length())
        title = f"zero-shot target dev ({config.test_lang})"

    ds = SentimentDataset(records, tokenizer, max_len, has_labels=True)
    loader = DataLoader(ds, batch_size=config.eval_batch_size, collate_fn=collate_batch)
    metrics, raw = evaluate_model(model, loader, device, config)
    bias = meta.get("sentiment_bias")
    if bias:
        metrics = compute_metrics(
            apply_sentiment_bias(raw["sentiment_logits"], bias),
            raw["sentiment_points"],
            raw["emotion_probs"],
            raw["sentiment_labels"],
            raw["sentiment_point_true"],
            raw["emotion_true"],
        )
    log(f"\n=== {config.direction} | {title} ===")
    log(format_metrics(metrics))


def collect_submissions() -> None:
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    pred_dir = OUTPUT_DIR / "predictions"
    for direction in ["zh2en", "en2zh"]:
        src = pred_dir / f"task2_{direction}_pred.jsonl"
        dst = SUBMISSIONS_DIR / f"task2_{direction}_pred.jsonl"
        if not src.exists():
            log(f"[WARN] 缺少: {src}")
            continue
        shutil.copy2(src, dst)
        n = sum(1 for line in open(dst, encoding="utf-8") if line.strip())
        log(f"[OK] {dst.name} ({n} lines)")


def resolve_checkpoint(config: Task2Config, allow_fallback: bool) -> Path:
    ckpt = config.checkpoint_dir()
    if (ckpt / "model.pt").exists():
        return ckpt
    if allow_fallback:
        src_lang = config.train_lang
        fallback = TASK1_DIR / "outputs" / f"{src_lang}_best"
        if (fallback / "model.pt").exists():
            log(f"[WARN] {config.direction} 无 checkpoint，回退 Task1/{src_lang}_best")
            return fallback
    raise FileNotFoundError(
        f"缺少 checkpoint: {config.direction}\n"
        "请先训练: python run_all.py"
    )


def parse_args():
    p = argparse.ArgumentParser(description="Task2 一键运行")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_epochs", type=int, default=None)
    p.add_argument("--model_name", default="microsoft/mdeberta-v3-base")
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument(
        "--no_init",
        action="store_true",
        help="不从 Task1 checkpoint 热启动",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log("Task2 跨语言零样本迁移 Pipeline")
    ensure_model()
    ensure_local_model(args.model_name)

    overrides = {"batch_size": args.batch_size}
    if args.num_epochs is not None:
        overrides["num_epochs"] = args.num_epochs
    if args.no_init:
        overrides["init_checkpoint"] = None

    results = {}

    for direction in ["zh2en", "en2zh"]:
        config = Task2Config.for_direction(
            direction, model_name=args.model_name, **overrides
        )

        if not args.skip_train:
            log(f"\n{'=' * 60}\nTraining {direction.upper()}\n{'=' * 60}")
            t0 = time.time()
            out = train(config)
            results[direction] = out["best_score"]
            log(f"{direction} done in {time.time() - t0:.0f}s, score={out['best_score']:.4f}")

        log(f"\n--- Predict {direction} ---")
        ckpt = resolve_checkpoint(config, allow_fallback=args.skip_train)
        predict_direction(config, checkpoint_dir=ckpt)

        if not args.skip_eval and ckpt.exists():
            evaluate_direction(config, "target_dev", checkpoint_dir=ckpt)

    collect_submissions()

    log(f"\n{'=' * 60}\n完成")
    if results:
        for d, s in results.items():
            log(f"  {d}: {s:.4f}")
    log(f"提交文件目录: {SUBMISSIONS_DIR}")
    log("  - task2_zh2en_pred.jsonl")
    log("  - task2_en2zh_pred.jsonl")


if __name__ == "__main__":
    main()
