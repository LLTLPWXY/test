"""从 hf-mirror 直链下载 XLM-RoBERTa-large 核心文件。"""

from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_DIR = ROOT / "models" / "xlm-roberta-large"
BASE_URL = "https://hf-mirror.com/xlm-roberta-large/resolve/main"

FILES = [
    "config.json",
    "model.safetensors",
    "sentencepiece.bpe.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip (exists): {dest.name}")
        return

    print(f"downloading: {dest.name}")
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=600) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024
        with open(dest, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    print(f"\r  {dest.name}: {pct}% ({downloaded // 1024 // 1024}MB)", end="", flush=True)
        print()


def download_model() -> Path:
    LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download_file(f"{BASE_URL}/{name}", LOCAL_MODEL_DIR / name)
    return LOCAL_MODEL_DIR


if __name__ == "__main__":
    path = download_model()
    print(f"Model ready: {path}")
