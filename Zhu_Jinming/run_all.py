#!/usr/bin/env python
"""
BCCL-CSA 2026 一键运行脚本

运行一次即可完成：
  1. 检查/提示预训练模型
  2. Task1：中英文训练 → 验证集评估 → 测试集预测
  3. Task2：zh2en / en2zh 零样本迁移训练 → 评估 → 预测
  4. 汇总提交文件到 submissions/

用法：
  cd /path/to/-BCCL-CSA-2026--main
  python run_all.py

  # 仅预测（跳过训练，使用已有 checkpoint）
  python run_all.py --skip_train

  # 自定义 batch / epoch
  python run_all.py --batch_size 2 --num_epochs 12
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
TASK1_DIR = PROJECT_ROOT / "task1"
TASK2_DIR = PROJECT_ROOT / "task2"
MODELS_DIR = PROJECT_ROOT / "models"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
LOG_DIR = PROJECT_ROOT / "outputs" / "pipeline_logs"


def log(msg: str) -> None:
    print(msg, flush=True)


def run_step(title: str, cmd: list[str], cwd: Path) -> None:
    log(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    log(f"$ cd {cwd} && {' '.join(cmd)}")
    t0 = time.time()
    subprocess.run(cmd, cwd=str(cwd), check=True)
    log(f"Done in {time.time() - t0:.1f}s")


def model_ready() -> bool:
    if not (MODELS_DIR / "config.json").exists():
        return False
    weights = list(MODELS_DIR.glob("pytorch_model*.bin")) + list(
        MODELS_DIR.glob("*.safetensors")
    )
    weights = [w for w in weights if "generator" not in w.name.lower()]
    return any(w.stat().st_size > 1_000_000 for w in weights)


def ensure_model(download: bool) -> None:
    if model_ready():
        log(f"[OK] 预训练模型已就绪: {MODELS_DIR}")
        return
    if download:
        log("[...] 下载预训练模型（首次运行需要联网）...")
        run_step(
            "Download mDeBERTa-v3-base",
            [sys.executable, "download_model.py"],
            TASK1_DIR,
        )
        if not model_ready():
            raise RuntimeError("模型下载后仍不可用，请检查磁盘空间与网络。")
        return
    raise FileNotFoundError(
        f"未找到本地模型: {MODELS_DIR}\n"
        "请先下载模型再运行：\n"
        "  cd task1\n"
        "  export HF_ENDPOINT=https://hf-mirror.com   # 国内镜像（可选）\n"
        "  python download_model.py\n\n"
        "或一键下载：\n"
        "  python run_all.py --download_model"
    )


def read_best_score(checkpoint_dir: Path) -> dict | None:
    cfg = checkpoint_dir / "train_config.json"
    if not cfg.exists():
        return None
    with open(cfg, encoding="utf-8") as f:
        meta = json.load(f)
    return {
        "best_score": meta.get("best_score"),
        "metrics": meta.get("metrics", {}),
    }


def evaluate_task1() -> dict:
    scores = {}
    for lang in ["zh", "en"]:
        log(f"\n--- Task1 {lang.upper()} dev ---")
        subprocess.run(
            [
                sys.executable,
                "evaluate.py",
                "--lang",
                lang,
                "--split",
                "dev",
            ],
            cwd=str(TASK1_DIR),
            check=True,
        )
        info = read_best_score(TASK1_DIR / "outputs" / f"{lang}_best")
        if info:
            scores[lang] = info["best_score"]
    return scores


def evaluate_task2() -> dict:
    scores = {}
    for direction in ["zh2en", "en2zh"]:
        ckpt = TASK2_DIR / "outputs" / f"{direction}_best"
        if not (ckpt / "model.pt").exists():
            log(f"[WARN] 跳过 Task2 {direction} 评估（无 checkpoint）")
            continue
        log(f"\n--- Task2 {direction.upper()} zero-shot target dev ---")
        subprocess.run(
            [
                sys.executable,
                "evaluate.py",
                "--direction",
                direction,
                "--split",
                "target_dev",
            ],
            cwd=str(TASK2_DIR),
            check=True,
        )
        info = read_best_score(ckpt)
        if info:
            scores[direction] = info["best_score"]
    return scores


def task2_checkpoint(direction: str) -> Path | None:
    ckpt = TASK2_DIR / "outputs" / f"{direction}_best"
    if (ckpt / "model.pt").exists():
        return ckpt
    return None


def task2_fallback_checkpoint(direction: str) -> Path | None:
    src_lang = "zh" if direction == "zh2en" else "en"
    ckpt = TASK1_DIR / "outputs" / f"{src_lang}_best"
    if (ckpt / "model.pt").exists():
        return ckpt
    return None


def run_task2_predict(allow_fallback: bool) -> None:
    for direction in ["zh2en", "en2zh"]:
        ckpt = task2_checkpoint(direction)
        if ckpt is None and allow_fallback:
            ckpt = task2_fallback_checkpoint(direction)
            if ckpt:
                log(
                    f"[WARN] Task2/{direction} 未训练，"
                    f"零样本回退到 Task1/{ckpt.parent.name}"
                )
        if ckpt is None:
            raise FileNotFoundError(
                f"缺少 Task2 checkpoint: {direction}\n"
                "请先完整训练: python run_all.py"
            )
        run_step(
            f"Task2: Predict {direction}",
            [
                sys.executable,
                "predict.py",
                "--direction",
                direction,
                "--checkpoint_dir",
                str(ckpt),
            ],
            TASK2_DIR,
        )


def collect_submissions() -> dict[str, Path]:
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "task1_pred.jsonl": TASK1_DIR / "outputs" / "predictions" / "task1_pred.jsonl",
        "task2_zh2en_pred.jsonl": TASK2_DIR
        / "outputs"
        / "predictions"
        / "task2_zh2en_pred.jsonl",
        "task2_en2zh_pred.jsonl": TASK2_DIR
        / "outputs"
        / "predictions"
        / "task2_en2zh_pred.jsonl",
    }
    saved = {}
    for name, src in mapping.items():
        if not src.exists():
            log(f"[WARN] 缺少预测文件: {src}")
            continue
        dst = SUBMISSIONS_DIR / name
        shutil.copy2(src, dst)
        saved[name] = dst
        n_lines = sum(1 for line in open(dst, encoding="utf-8") if line.strip())
        log(f"[OK] {name}  ({n_lines} lines) -> {dst}")
    return saved


def print_summary(
    task1_scores: dict,
    task2_scores: dict,
    submissions: dict[str, Path],
) -> None:
    log(f"\n{'=' * 70}")
    log("运行完成 — 结果汇总")
    log(f"{'=' * 70}")

    if task1_scores:
        log("\nTask1 验证集 Official Score:")
        for lang, sc in task1_scores.items():
            log(f"  {lang.upper()}: {sc:.4f}" if sc else f"  {lang.upper()}: N/A")

    if task2_scores:
        log("\nTask2 checkpoint 记录分数:")
        for direction, sc in task2_scores.items():
            log(f"  {direction}: {sc:.4f}" if sc else f"  {direction}: N/A")

    log("\n提交文件:")
    for name, path in submissions.items():
        log(f"  {name} -> {path}")

    log(f"\n输出目录: Task1={TASK1_DIR/'outputs'}  Task2={TASK2_DIR/'outputs'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BCCL-CSA 2026 一键运行 Task1 + Task2")
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_epochs", type=int, default=12)
    p.add_argument("--model_name", default="microsoft/mdeberta-v3-base")
    p.add_argument(
        "--skip_train",
        action="store_true",
        help="跳过训练，仅用已有 checkpoint 做预测",
    )
    p.add_argument("--skip_task1", action="store_true")
    p.add_argument("--skip_task2", action="store_true")
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument(
        "--download_model",
        action="store_true",
        help="若本地无模型则自动下载",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log("BCCL-CSA 2026 Pipeline")
    log(f"Project root: {PROJECT_ROOT}")
    ensure_model(download=args.download_model)

    task1_scores: dict = {}
    task2_scores: dict = {}

    if not args.skip_task1:
        if not args.skip_train:
            run_step(
                "Task1: Train ZH + EN",
                [
                    sys.executable,
                    "run_all.py",
                    "--batch_size",
                    str(args.batch_size),
                    "--num_epochs",
                    str(args.num_epochs),
                    "--model_name",
                    args.model_name,
                ],
                TASK1_DIR,
            )
        run_step(
            "Task1: Predict test sets",
            [sys.executable, "predict.py", "--lang", "both"],
            TASK1_DIR,
        )
        if not args.skip_eval:
            task1_scores = evaluate_task1()

    if not args.skip_task2:
        if not args.skip_train:
            cmd = [
                sys.executable,
                "run_all.py",
                "--batch_size",
                str(args.batch_size),
                "--model_name",
                args.model_name,
                "--num_epochs",
                str(args.num_epochs),
            ]
            run_step("Task2: Train zh2en + en2zh", cmd, TASK2_DIR)
        run_task2_predict(allow_fallback=args.skip_train)
        if not args.skip_eval:
            task2_scores = evaluate_task2()

    submissions = collect_submissions()
    print_summary(task1_scores, task2_scores, submissions)


if __name__ == "__main__":
    main()
