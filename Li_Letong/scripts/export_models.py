"""导出对外交付用的 models 目录（model_1/2/3，含 task_heads.pt）。"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = ROOT / "outputs"
EXPORT_ROOT = ROOT / "models"

# 对外命名约定：model_3 对应 Task3 joint
EXPORT_MAP = {
    "model_1": OUTPUT_ROOT / "task1_zh",
    "model_2": OUTPUT_ROOT / "task2_zh2en",
    "model_3": OUTPUT_ROOT / "joint",
}

CKPT_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "sentencepiece.bpe.model",
)


def ensure_task_heads(ckpt_dir: Path) -> None:
    heads = ckpt_dir / "heads.pt"
    task_heads = ckpt_dir / "task_heads.pt"
    if task_heads.exists():
        return
    if not heads.exists():
        raise FileNotFoundError(f"{ckpt_dir} missing heads.pt / task_heads.pt")
    shutil.copy2(heads, task_heads)


def export_one(name: str, source_task: Path, dest_root: Path) -> Path:
    src = source_task / "best"
    if not src.exists():
        raise FileNotFoundError(f"checkpoint not found: {src}")

    ensure_task_heads(src)

    dest = dest_root / name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    for filename in CKPT_FILES:
        src_file = src / filename
        if src_file.exists():
            shutil.copy2(src_file, dest / filename)

    shutil.copy2(src / "task_heads.pt", dest / "task_heads.pt")
    metrics = source_task / "best_metrics.json"
    if metrics.exists():
        shutil.copy2(metrics, dest / "best_metrics.json")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export models/model_1..3 for external deployment")
    parser.add_argument("--dest", type=Path, default=EXPORT_ROOT, help="export root (default: models/)")
    parser.add_argument("--only", type=str, default=None, help="comma-separated: model_1,model_2,model_3")
    args = parser.parse_args()

    selected = list(EXPORT_MAP.keys())
    if args.only:
        selected = [x.strip() for x in args.only.split(",") if x.strip()]

    args.dest.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    for name in selected:
        if name not in EXPORT_MAP:
            raise ValueError(f"unknown model name: {name}")
        path = export_one(name, EXPORT_MAP[name], args.dest)
        exported.append(path)
        print(f"exported: {path}")

    print(f"\nDone. {len(exported)} model(s) ready under {args.dest}")


if __name__ == "__main__":
    main()
