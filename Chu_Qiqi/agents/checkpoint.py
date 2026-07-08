import json
import os
from typing import Any

from config import OUTPUT_DIR

CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, ".checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def _path(task_label: str) -> str:
    safe = task_label.replace("/", "_").replace("\\", "_")
    return os.path.join(CHECKPOINT_DIR, f"{safe}.json")


def load_ids(task_label: str) -> set[int]:
    p = _path(task_label)
    if not os.path.exists(p):
        return set()
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        return set(data) if isinstance(data, list) else set()
    except (json.JSONDecodeError, OSError):
        return set()


def save_id(task_label: str, sample_id: int):
    ids = load_ids(task_label)
    ids.add(sample_id)
    with open(_path(task_label), "w", encoding="utf-8") as f:
        json.dump(sorted(ids), f)


def append_pred(task_label: str, pred: dict):
    pred_path = os.path.join(OUTPUT_DIR, f"{task_label}_pred.jsonl")
    with open(pred_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(pred, ensure_ascii=False) + "\n")


def load_all_preds(task_label: str) -> list[dict]:
    pred_path = os.path.join(OUTPUT_DIR, f"{task_label}_pred.jsonl")
    if not os.path.exists(pred_path):
        return []
    preds = []
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                preds.append(json.loads(line))
    return preds


def reset_checkpoint(task_label: str):
    p = _path(task_label)
    if os.path.exists(p):
        os.remove(p)
    pred_path = os.path.join(OUTPUT_DIR, f"{task_label}_pred.jsonl")
    if os.path.exists(pred_path):
        os.remove(pred_path)
