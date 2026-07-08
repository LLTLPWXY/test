#!/usr/bin/env python
"""
Task3 一键运行：平行文本一致性评估

评分细则 §6：
  Score_Pair = 0.4×LabelConsistency + 0.3×EMOS_cross + 0.3×CorrectnessAnchor

流程：
  1. 检查预训练模型
  2. 训练 PairConsistencyModel（初始化自 Task1 权重平均，不修改 Task1）
  3. dev 集评估 Score_Pair
  4. 预测 test_pairs → task3/outputs/

用法：
  cd task3
  python run_all.py

  python run_all.py --skip_train              # 无 Task3 模型时用 Task1 双模型预测
  python run_all.py --batch_size 4 --num_epochs 10
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.config import OUTPUT_DIR, SUBMISSIONS_DIR, Task3Config
from src.metrics import format_task3_metrics
from src.predict import predict_test_pairs, save_predictions
from src.task1_bridge import load
from src.train import train

_t1 = load()
ensure_local_model = _t1["ensure_local_model"]


def log(msg: str) -> None:
    print(msg, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="Task3 one-click pipeline")
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--skip_task1_init", action="store_true")
    p.add_argument("--no_fuse", action="store_true")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_epochs", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    log("Task3 平行文本一致性 Pipeline")
    ensure_local_model("microsoft/mdeberta-v3-base")

    config = Task3Config(
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        init_from_task1=not args.skip_task1_init,
        fuse_predictions=not args.no_fuse,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    result = {"best_score": None}
    has_ckpt = (config.checkpoint_dir() / "model.pt").exists()

    if not args.skip_train:
        log("\n=== Train pair consistency model ===")
        result = train(config)
        log(f"Best dev Score_Pair: {result['best_score']:.4f}")
        has_ckpt = True
    elif has_ckpt:
        log(f"[OK] 使用已有 checkpoint: {config.checkpoint_dir()}")

    if has_ckpt and not args.skip_train:
        from src.evaluate import load_pair_model_for_eval
        from src.data import PairDataset, collate_pairs, merge_parallel_records
        import torch
        from torch.utils.data import DataLoader
        from src.train import evaluate_pairs

        dev_zh, dev_en = config.dev_pairs_source()
        dev_records = merge_parallel_records(dev_zh, dev_en)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, tokenizer, meta = load_pair_model_for_eval(
            config.checkpoint_dir(), device
        )
        config.fuse_predictions = meta.get("fuse_predictions", config.fuse_predictions)
        dev_ds = PairDataset(
            dev_records,
            tokenizer,
            tokenizer,
            meta.get("zh_max_length", config.zh_max_length()),
            meta.get("en_max_length", config.en_max_length()),
        )
        loader = DataLoader(
            dev_ds,
            batch_size=config.eval_batch_size,
            shuffle=False,
            collate_fn=collate_pairs,
        )
        dev_metrics = evaluate_pairs(model, loader, device, config)
        metrics_path = config.output_dir / "dev_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(dev_metrics, f, indent=2, ensure_ascii=False)
        log("\n=== Dev metrics ===")
        log(format_task3_metrics(dev_metrics))
        result["best_score"] = dev_metrics["official_score"]
    elif has_ckpt and (config.output_dir / "dev_metrics.json").exists():
        with open(config.output_dir / "dev_metrics.json", encoding="utf-8") as f:
            result["best_score"] = json.load(f).get("official_score")

    log("\n=== Predict test pairs ===")
    preds = predict_test_pairs(
        config, allow_task1_fallback=args.skip_train and not has_ckpt
    )
    pred_path = config.output_dir / "predictions" / "task3_pred.jsonl"
    save_predictions(preds, pred_path)

    sub_path = SUBMISSIONS_DIR / "task3_pred.jsonl"
    shutil.copy2(pred_path, sub_path)

    log(f"\n{'=' * 60}\n完成")
    if result.get("best_score") is not None:
        log(f"Dev Score_Pair: {result['best_score']:.4f}")
    log(f"预测: {pred_path}")
    log(f"提交副本: {sub_path}")
    log(f"Checkpoint: {config.checkpoint_dir()}")
    log(f"训练历史: {config.output_dir / 'train_history.json'}")


if __name__ == "__main__":
    main()
