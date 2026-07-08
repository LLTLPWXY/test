#!/usr/bin/env python
"""Download HuggingFace model into project models/ directory."""

from __future__ import annotations

import argparse
import os
import sys

from transformers import AutoModel

from src.config import DEFAULT_HF_MODEL, local_model_dir, resolve_model_path
from src.data import load_tokenizer


def verify_model(model_path: str) -> bool:
    try:
        model = AutoModel.from_pretrained(model_path, local_files_only=True)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Model loaded OK: {n_params:,} parameters")
        del model
        return True
    except OSError as e:
        print(f"Model load FAILED: {e}")
        return False


def download_to_project(hf_repo_id: str) -> str:
    local_dir = local_model_dir(hf_repo_id)
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"Target directory: {local_dir}")
    print(f"Downloading from HuggingFace: {hf_repo_id}")

    tokenizer = load_tokenizer(hf_repo_id)
    tokenizer.save_pretrained(local_dir)
    print("Tokenizer saved")

    model = AutoModel.from_pretrained(hf_repo_id)
    model.save_pretrained(local_dir)
    print("Model weights saved")

    return str(local_dir)


def main() -> None:
    if not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print(f"Using HF mirror: {os.environ['HF_ENDPOINT']}")

    parser = argparse.ArgumentParser(
        description="Download model into -BCCL-CSA-2026--main/models/"
    )
    parser.add_argument(
        "--model_name",
        default=DEFAULT_HF_MODEL,
        help="HuggingFace model id, e.g. microsoft/mdeberta-v3-base",
    )
    args = parser.parse_args()

    local_path = download_to_project(args.model_name)

    print(f"\nVerifying {local_path} ...")
    if not verify_model(local_path):
        print("\n下载不完整。请检查磁盘空间后重试。")
        sys.exit(1)

    print(f"\nDone. Model saved to:\n  {local_path}")
    print("\nNow run training (will auto-use local model):")
    print("  python run_all.py")


if __name__ == "__main__":
    main()
