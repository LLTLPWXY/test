#!/usr/bin/env python3
"""
Post-processing experiments for Track-A sentiment analysis.
Apply non-LLM correction rules to existing predictions.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shared"))

import json
import argparse
from datetime import datetime

from config import (
    TASK1_DIR, TASK2_DIR, TASK3_DIR, OUTPUT_DIR,
    EMOTION_KEYS, SENTIMENT_LABELS,
)

from evaluate import (
    score_task1_or_2, score_task3, compute_transfer_gap,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_jsonl(path: str) -> list[dict]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_labeled_pairs(zh_path: str, en_path: str) -> list[dict]:
    zh_data = load_jsonl(zh_path)
    en_data = load_jsonl(en_path)
    en_map = {d["id"]: d for d in en_data}
    pairs = []
    for zh_item in zh_data:
        en_item = en_map.get(zh_item["id"])
        if en_item:
            pairs.append({
                "id": zh_item["id"],
                "zh": {
                    "sentiment": zh_item["sentiment"],
                    "emotion": zh_item["emotion"],
                },
                "en": {
                    "sentiment": en_item["sentiment"],
                    "emotion": en_item["emotion"],
                },
            })
    return pairs


def apply_consistency(sentiment: dict, emotion: dict) -> dict:
    s = dict(sentiment)
    if not emotion:
        return s

    max_emo = max(EMOTION_KEYS, key=lambda k: emotion.get(k, 0))
    max_val = emotion.get(max_emo, 0)
    label = s.get("label", "neutral")

    if max_emo == "neutral" and label != "neutral":
        others = {k: v for k, v in emotion.items() if k != "neutral"}
        next_best = max(others.values()) if others else 0
        if max_val > 0.5 and (max_val - next_best) > 0.1:
            s["label"] = "neutral"
            s["point"] = 0.0
            return s

    negative_emos = {"angry", "sad", "fearful", "disgusted"}
    if max_emo == "happy" and label == "negative":
        s["label"] = "positive"
        s["point"] = abs(s.get("point", 0.0))
        return s

    if max_emo in negative_emos and label == "positive":
        s["label"] = "negative"
        s["point"] = -abs(s.get("point", 0.0))
        return s

    return s


def apply_confidence(sentiment: dict, emotion: dict) -> dict:
    s = dict(sentiment)
    if "point" not in sentiment:
        return s
    point = sentiment["point"]
    label = s.get("label", "neutral")

    if abs(point) < 0.2 and label != "neutral":
        s["label"] = "neutral"
        s["point"] = 0.0
    elif point > 0.5 and label == "neutral":
        s["label"] = "positive"
    elif point < -0.5 and label == "neutral":
        s["label"] = "negative"

    return s


def apply_combined(sentiment: dict, emotion: dict) -> dict:
    s = apply_consistency(sentiment, emotion)
    return apply_confidence(s, emotion)


SCHEMES = {
    "consistency": apply_consistency,
    "confidence": apply_confidence,
    "combined": apply_combined,
}


def compute_delta(orig_labels: list[str], post_labels: list[str],
                  true_labels: list[str]) -> dict:
    changed = fixed = broken = 0
    for o, p, t in zip(orig_labels, post_labels, true_labels):
        if o != p:
            changed += 1
            if o != t and p == t:
                fixed += 1
            elif o == t and p != t:
                broken += 1
    return {
        "n_total": len(orig_labels),
        "n_changed": changed,
        "n_fixed": fixed,
        "n_broken": broken,
        "net_gain": fixed - broken,
    }


def process_task12(source_dir: str, output_dir: str, scheme_fn,
                   task_specs: list[tuple[str, str, str]]) -> tuple[dict, dict]:
    results = {}
    deltas = {}

    for task_key, gt_path, src_filename in task_specs:
        src = os.path.join(source_dir, src_filename)
        if not os.path.exists(src):
            print(f"  SKIP {task_key}: missing {src_filename}")
            continue

        preds = load_jsonl(src)
        gt_data = load_jsonl(gt_path)
        gt_map = {d["id"]: d for d in gt_data}

        ap, ag = [], []
        for p in preds:
            g = gt_map.get(p["id"])
            if g and not p.get("_error"):
                ap.append(p)
                ag.append(g)

        orig_labels = [p["sentiment"]["label"] for p in ap]
        true_labels = [g["sentiment"]["label"] for g in ag]

        post_preds = []
        post_labels = []
        for p, g in zip(ap, ag):
            new_p = json.loads(json.dumps(p))
            new_p["sentiment"] = scheme_fn(p["sentiment"], p["emotion"])
            post_preds.append(new_p)
            post_labels.append(new_p["sentiment"]["label"])

        save_jsonl(post_preds, os.path.join(output_dir, src_filename))

        pred_em = [p["emotion"] for p in post_preds]
        true_em = [g["emotion"] for g in ag]
        pred_pts = [p["sentiment"].get("point", 0.0) for p in post_preds]
        true_pts = [g["sentiment"].get("point", 0.0) for g in ag]

        m = score_task1_or_2(true_labels, post_labels, pred_em, true_em,
                             pred_pts, true_pts)
        results[task_key] = m
        deltas[task_key] = compute_delta(orig_labels, post_labels, true_labels)

        print(f"  {task_key}: score={m['score']:.4f}  "
              f"changed={deltas[task_key]['n_changed']}  "
              f"fixed={deltas[task_key]['n_fixed']}  "
              f"broken={deltas[task_key]['n_broken']}  "
              f"net={deltas[task_key]['net_gain']:+d}")

    return results, deltas


def process_task3(source_dir: str, output_dir: str, scheme_fn) -> tuple[dict, dict]:
    src = os.path.join(source_dir, "task3_predictions.jsonl")
    if not os.path.exists(src):
        print("  SKIP task3: missing task3_predictions.jsonl")
        return {}, {}

    preds = load_jsonl(src)
    pairs = build_labeled_pairs(
        os.path.join(TASK1_DIR, "zh_dev.jsonl"),
        os.path.join(TASK1_DIR, "en_dev.jsonl"),
    )
    gt_map = {p["id"]: p for p in pairs}

    ap, ag = [], []
    for p in preds:
        g = gt_map.get(p["id"])
        if g and not p.get("_error"):
            ap.append(p)
            ag.append(g)

    orig_zh_l = [p["zh"]["sentiment"]["label"] for p in ap]
    orig_en_l = [p["en"]["sentiment"]["label"] for p in ap]
    true_zh_l = [g["zh"]["sentiment"]["label"] for g in ag]
    true_en_l = [g["en"]["sentiment"]["label"] for g in ag]
    true_zh_em = [g["zh"]["emotion"] for g in ag]
    true_en_em = [g["en"]["emotion"] for g in ag]
    true_zh_pt = [g["zh"]["sentiment"].get("point", 0.0) for g in ag]
    true_en_pt = [g["en"]["sentiment"].get("point", 0.0) for g in ag]

    post_preds = []
    for p in ap:
        new_p = {
            "id": p["id"],
            "zh": {
                "sentiment": scheme_fn(p["zh"]["sentiment"], p["zh"]["emotion"]),
                "emotion": p["zh"]["emotion"],
            },
            "en": {
                "sentiment": scheme_fn(p["en"]["sentiment"], p["en"]["emotion"]),
                "emotion": p["en"]["emotion"],
            },
        }
        if "_raw" in p:
            new_p["_raw"] = p["_raw"]
        post_preds.append(new_p)

    save_jsonl(post_preds, os.path.join(output_dir, "task3_predictions.jsonl"))

    m = score_task3(post_preds, true_zh_l, true_en_l,
                    true_zh_em, true_en_em, true_zh_pt, true_en_pt)
    post_zh_l = [p["zh"]["sentiment"]["label"] for p in post_preds]
    post_en_l = [p["en"]["sentiment"]["label"] for p in post_preds]

    dz = compute_delta(orig_zh_l, post_zh_l, true_zh_l)
    de = compute_delta(orig_en_l, post_en_l, true_en_l)

    print(f"  task3: score={m['score']:.4f}  "
          f"zh_changed={dz['n_changed']}  en_changed={de['n_changed']}  "
          f"zh_net={dz['net_gain']:+d}  en_net={de['net_gain']:+d}")

    return {"task3": m}, {"task3_zh": dz, "task3_en": de}


def main():
    parser = argparse.ArgumentParser(description="Post-processing experiments")
    parser.add_argument("--source", required=True,
                        choices=["baseline", "book_diverse",
                                 "prompt_consistency", "self_consistency_voting",
                                 "contrastive_fewshot"])
    parser.add_argument("--scheme", required=True,
                        choices=["consistency", "confidence", "combined", "all"])
    args = parser.parse_args()

    source_map = {
        "baseline": os.path.join(ROOT, "baseline", "output"),
        "book_diverse": os.path.join(ROOT, "improved", "book_diverse", "output"),
        "prompt_consistency": os.path.join(ROOT, "improved", "prompt_consistency", "output"),
        "self_consistency_voting": os.path.join(ROOT, "improved", "self_consistency_voting", "output"),
        "contrastive_fewshot": os.path.join(ROOT, "improved", "contrastive_fewshot", "output"),
    }
    source_dir = source_map[args.source]

    print(f"Source: {args.source}  ({source_dir})\n")

    task_specs = [
        ("task1_zh",     os.path.join(TASK1_DIR, "zh_dev.jsonl"),  "task1_zh_dev_pred.jsonl"),
        ("task1_en",     os.path.join(TASK1_DIR, "en_dev.jsonl"),  "task1_en_dev_pred.jsonl"),
        ("task2_zh2en",  os.path.join(TASK2_DIR, "dev_en.jsonl"),  "task2_zh2en_dev_pred.jsonl"),
        ("task2_en2zh",  os.path.join(TASK2_DIR, "dev_zh.jsonl"),  "task2_en2zh_dev_pred.jsonl"),
    ]

    schemes_to_run = list(SCHEMES.keys()) if args.scheme == "all" else [args.scheme]

    for sn in schemes_to_run:
        print(f"{'='*60}")
        print(f"Scheme: {sn}")
        print(f"{'='*60}")

        fn = SCHEMES[sn]
        out_dir = os.path.join(OUTPUT_DIR, args.source, sn)

        results, deltas = process_task12(source_dir, out_dir, fn, task_specs)
        r3, d3 = process_task3(source_dir, out_dir, fn)
        results.update(r3)
        deltas.update(d3)

        t1m = {k: v for k, v in results.items() if k.startswith("task1")}
        t2m = {k: v for k, v in results.items() if k.startswith("task2")}
        gap = compute_transfer_gap(t1m, t2m) if t1m and t2m else {}

        record = {
            "timestamp": datetime.now().isoformat(),
            "mode": "dev",
            "model": "deepseek-v4-pro",
            "source": args.source,
            "scheme": sn,
            "tasks": results,
            "transfer_gap": gap,
        }
        rp = os.path.join(out_dir, "results.json")
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        print(f"\n  -> {rp}")

        dp = os.path.join(out_dir, "delta.json")
        with open(dp, "w", encoding="utf-8") as f:
            json.dump(deltas, f, ensure_ascii=False, indent=2)
        print(f"  -> {dp}")


if __name__ == "__main__":
    main()
