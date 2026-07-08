"""校验提交文件是否符合 BCCL-CSA 2026 提交模板。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DATA_ROOT, EMOTION_KEYS
from src.dataset import load_jsonl

VALID_LABELS = {"positive", "neutral", "negative"}


def _check_emotion(name: str, emotion: dict, errors: list[str]) -> None:
    keys = list(emotion.keys())
    if keys != list(EMOTION_KEYS):
        errors.append(f"{name}: emotion 键顺序/名称不符，期望 {EMOTION_KEYS}，实际 {keys}")
    total = 0.0
    for key in EMOTION_KEYS:
        val = emotion[key]
        if val < 0:
            errors.append(f"{name}: emotion.{key} 为负数 ({val})")
        if round(val, 2) != val:
            errors.append(f"{name}: emotion.{key} 应为 2 位小数 ({val})")
        total += val
    if abs(total - 1.0) > 0.011:
        errors.append(f"{name}: emotion 总和应为 1，实际 {total:.4f}")


def validate_task12(path: Path, test_path: Path) -> list[str]:
    errors: list[str] = []
    test_ids = {r["id"] for r in load_jsonl(test_path)}
    pred_ids: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pred_ids.append(row["id"])
        if set(row.keys()) != {"id", "sentiment", "emotion"}:
            errors.append(f"id={row['id']}: 顶层字段应为 id/sentiment/emotion")
        label = row["sentiment"]["label"]
        if label not in VALID_LABELS:
            errors.append(f"id={row['id']}: 非法 label {label}")
        point = row["sentiment"]["point"]
        if not isinstance(point, (int, float)):
            errors.append(f"id={row['id']}: point 非数值")
        elif point < -1 or point > 1:
            errors.append(f"id={row['id']}: point 超出 [-1,1] ({point})")
        elif round(float(point), 2) != float(point):
            errors.append(f"id={row['id']}: point 应为 2 位小数 ({point})")
        _check_emotion(f"id={row['id']}", row["emotion"], errors)
    if set(pred_ids) != test_ids:
        errors.append(f"{path.name}: id 与测试集不一致 (预测 {len(pred_ids)}，测试 {len(test_ids)})")
    return errors


def validate_task3(path: Path, test_path: Path) -> list[str]:
    errors: list[str] = []
    test_ids = {r["id"] for r in load_jsonl(test_path)}
    pred_ids: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pred_ids.append(row["id"])
        if list(row.keys()) != ["id", "zh", "en"]:
            errors.append(f"id={row['id']}: 顶层字段顺序应为 id, zh, en")
        for side in ("zh", "en"):
            block = row[side]
            if set(block.keys()) != {"sentiment", "emotion"}:
                errors.append(f"id={row['id']}.{side}: 字段应为 sentiment/emotion")
            if set(block["sentiment"].keys()) != {"label"}:
                errors.append(f"id={row['id']}.{side}: sentiment 仅含 label（无 point）")
            if block["sentiment"]["label"] not in VALID_LABELS:
                errors.append(f"id={row['id']}.{side}: 非法 label")
            _check_emotion(f"id={row['id']}.{side}", block["emotion"], errors)
    if set(pred_ids) != test_ids:
        errors.append(f"{path.name}: id 与测试集不一致")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit_dir", type=Path, default=ROOT / "submissions" / "myteam")
    args = parser.parse_args()
    data = DATA_ROOT
    checks = [
        ("task1_pred.jsonl", validate_task12, data / "task1" / "zh_test_public.jsonl"),
        ("task2_zh2en_pred.jsonl", validate_task12, data / "task2" / "test_en_public.jsonl"),
        ("task2_en2zh_pred.jsonl", validate_task12, data / "task2" / "test_zh_public.jsonl"),
        ("task3_pred.jsonl", validate_task3, data / "task3" / "test_pairs_public.jsonl"),
    ]
    all_errors: list[str] = []
    for filename, fn, test_path in checks:
        path = args.submit_dir / filename
        if not path.exists():
            all_errors.append(f"缺少文件: {filename}")
            continue
        all_errors.extend(fn(path, test_path))
    if all_errors:
        print("校验失败:")
        for err in all_errors:
            print(" -", err)
        sys.exit(1)
    print("全部提交文件符合模板要求。")


if __name__ == "__main__":
    main()
