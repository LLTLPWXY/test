#!/usr/bin/env python3
"""Apply combined postprocessing (consistency + confidence) to book_diverse T1/T2 test predictions. T3 is copied unchanged."""

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "postprocessing"))
from run_postprocess import apply_combined


T1_T2_FILES = ["task1_pred.jsonl", "task2_zh2en_pred.jsonl", "task2_en2zh_pred.jsonl"]
T3_FILE = "task3_pred.jsonl"


def process_file(src: str, dst: str) -> dict:
    count = 0
    changed = 0
    with open(src, "r", encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            old_sent = dict(item["sentiment"])
            new_sent = apply_combined(item["sentiment"], item.get("emotion", {}))
            item["sentiment"] = new_sent
            if old_sent != new_sent:
                changed += 1
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return {"count": count, "changed": changed}


def main():
    parser = argparse.ArgumentParser(description="Apply combined postprocessing to book_diverse test preds")
    parser.add_argument("--source-dir", type=str, required=True,
                        help="Directory containing book_diverse test preds (task1_pred.jsonl, etc.)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for processed files")
    args = parser.parse_args()

    src_dir = os.path.abspath(args.source_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.isdir(src_dir):
        print(f"ERROR: source directory not found: {src_dir}")
        sys.exit(1)

    for fname in T1_T2_FILES:
        src = os.path.join(src_dir, fname)
        dst = os.path.join(out_dir, fname)
        if not os.path.exists(src):
            print(f"  [WARN] {fname} not found, skipping")
            continue
        info = process_file(src, dst)
        print(f"  {fname}: {info['count']} lines, {info['changed']} changed ({info['changed']/info['count']*100:.1f}%)")

    t3_src = os.path.join(src_dir, T3_FILE)
    t3_dst = os.path.join(out_dir, T3_FILE)
    if os.path.exists(t3_src):
        shutil.copy2(t3_src, t3_dst)
        with open(t3_src, "r") as f:
            t3_count = sum(1 for l in f if l.strip())
        print(f"  {T3_FILE}: {t3_count} lines (copied unchanged)")
    else:
        print(f"  [WARN] {T3_FILE} not found")

    print(f"\nOutput written to: {out_dir}")


if __name__ == "__main__":
    main()
