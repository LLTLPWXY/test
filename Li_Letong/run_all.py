"""
BCCL-CSA 2026 全流程脚本。

默认（5 模型，batch_size=4，task1_zh 每 epoch 391 步）:
    .venv\\Scripts\\python.exe run_all.py --team_name myteam

lite 3 模型（更快）:
    .venv\\Scripts\\python.exe run_all.py --team_name myteam --lite

joint 单模型:
    .venv\\Scripts\\python.exe run_all.py --team_name myteam --joint-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs"
SUBMIT_ROOT = ROOT / "submissions"
JOINT_CKPT = OUTPUT_ROOT / "joint"

# joint-only：单模型覆盖全部提交（上次 Epoch5 score=0.738）
TRAIN_TASKS_JOINT = ["joint"]
PREDICT_PLAN_JOINT = [
    ("task1_zh", JOINT_CKPT, "task1_pred.jsonl"),
    ("task2_zh2en", JOINT_CKPT, "task2_zh2en_pred.jsonl"),
    ("task2_en2zh", JOINT_CKPT, "task2_en2zh_pred.jsonl"),
    ("task3", JOINT_CKPT, "task3_pred.jsonl"),
]

# lite：3 模型
TRAIN_TASKS_LITE = ["task1_zh", "task1_en", "joint"]
PREDICT_PLAN_LITE = [
    ("task1_zh", OUTPUT_ROOT / "task1_zh", "task1_pred.jsonl"),
    ("task2_zh2en", OUTPUT_ROOT / "task1_zh", "task2_zh2en_pred.jsonl"),
    ("task2_en2zh", OUTPUT_ROOT / "task1_en", "task2_en2zh_pred.jsonl"),
    ("task3", JOINT_CKPT, "task3_pred.jsonl"),
]

TRAIN_TASKS_FULL = ["task1_zh", "task1_en", "task2_zh2en", "task2_en2zh", "joint"]
PREDICT_PLAN_FULL = [
    ("task1_zh", OUTPUT_ROOT / "task1_zh", "task1_pred.jsonl"),
    ("task2_zh2en", OUTPUT_ROOT / "task2_zh2en", "task2_zh2en_pred.jsonl"),
    ("task2_en2zh", OUTPUT_ROOT / "task2_en2zh", "task2_en2zh_pred.jsonl"),
    ("task3", JOINT_CKPT, "task3_pred.jsonl"),
]

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def is_task_trained(task: str, min_score: float = 0.55) -> bool:
    """判断是否已有可用 checkpoint（避免重复训练）。"""
    best_dir = OUTPUT_ROOT / task / "best"
    metrics_path = OUTPUT_ROOT / task / "best_metrics.json"
    has_weights = (best_dir / "model.safetensors").exists() or (best_dir / "pytorch_model.bin").exists()
    has_heads = (best_dir / "task_heads.pt").exists() or (best_dir / "heads.pt").exists()
    if not (has_weights and has_heads):
        return False
    if not metrics_path.exists():
        return True
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        return float(data.get("best_score", 0)) >= min_score
    except (json.JSONDecodeError, ValueError):
        return True


def run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd))
    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team_name", default="team", help="队伍名，用于提交文件命名")
    parser.add_argument("--model_name", default="xlm-roberta-large")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--quick", action="store_true", help="1 epoch 快速调试")
    parser.add_argument("--joint-only", action="store_true", help="只训 joint 单模型")
    parser.add_argument("--lite", action="store_true", help="lite 3 模型（task2 复用 task1 checkpoint）")
    parser.add_argument("--full", action="store_true", help="同默认：训练全部 5 模型")
    parser.add_argument("--batch_size", type=int, default=4, help="task1_zh 约 391 步/epoch")
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--skip_completed", action="store_true", help="跳过已有 checkpoint 的任务")
    parser.add_argument("--low_vram", action="store_true", help="低显存：batch=2 + gradient checkpointing")
    parser.add_argument("--only_tasks", type=str, default=None, help="只训指定任务，逗号分隔")
    parser.add_argument("--num_epochs", type=int, default=6)
    args = parser.parse_args()

    if args.low_vram:
        args.batch_size = min(args.batch_size, 2)

    if args.joint_only:
        train_tasks, predict_plan, mode_label = TRAIN_TASKS_JOINT, PREDICT_PLAN_JOINT, "joint-only"
    elif args.lite:
        train_tasks, predict_plan, mode_label = TRAIN_TASKS_LITE, PREDICT_PLAN_LITE, "lite(3)"
    else:
        train_tasks, predict_plan, mode_label = TRAIN_TASKS_FULL, PREDICT_PLAN_FULL, "full(5)"

    epochs = 1 if args.quick else args.num_epochs
    train_flags = [
        "--batch_size", str(args.batch_size),
        "--num_epochs", str(epochs),
        "--max_length", str(args.max_length),
        "--model_name", args.model_name,
        "--num_workers", "0" if sys.platform == "win32" else "2",
    ]
    if args.low_vram:
        train_flags.append("--low_vram")
    predict_flags = [
        "--max_length", str(args.max_length),
        "--model_name", args.model_name,
        "--batch_size", "16",
    ]

    if not args.skip_train:
        model_path = ROOT / "models" / "xlm-roberta-large" / "config.json"
        if not model_path.exists():
            print("本地模型不存在，开始下载 xlm-roberta-large ...")
            run([sys.executable, str(ROOT / "scripts" / "download_model.py")])

        print(f"模式: {mode_label} | max_length={args.max_length} batch_size={args.batch_size} epochs={epochs}")
        if args.only_tasks:
            selected = [t.strip() for t in args.only_tasks.split(",") if t.strip()]
            train_tasks = [t for t in train_tasks if t in selected]
        for task in train_tasks:
            if args.skip_completed and is_task_trained(task):
                metrics_path = OUTPUT_ROOT / task / "best_metrics.json"
                print(f"\n=== Skip {task} (checkpoint exists, {metrics_path}) ===")
                continue
            print(f"\n=== Training {task} ===")
            run([sys.executable, "-m", "src.train", "--task", task, *train_flags])

    submit_dir = SUBMIT_ROOT / args.team_name
    submit_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Predict ===")
    for predict_task, checkpoint, filename in predict_plan:
        run([
            sys.executable, "-m", "src.predict",
            "--task", predict_task,
            "--checkpoint", str(checkpoint),
            "--output_file", str(submit_dir / filename),
            *predict_flags,
        ])

    zip_path = SUBMIT_ROOT / f"{args.team_name}_submit.zip"
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", submit_dir)
    print(f"\n提交包已生成: {zip_path}")
    print(f"包含文件: {list(submit_dir.glob('*.jsonl'))}")


if __name__ == "__main__":
    main()
