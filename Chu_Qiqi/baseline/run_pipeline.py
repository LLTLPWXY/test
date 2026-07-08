import argparse
import json
import os
import sys

from config import (
    EMOTION_KEYS,
    OUTPUT_DIR,
    PROMPT_DIR,
    TASK1_DIR,
    TASK2_DIR,
    TASK3_DIR,
)
from data_utils import (
    build_fewshot_crosslingual,
    build_fewshot_text,
    build_labeled_pairs,
    load_jsonl,
    save_jsonl,
    select_fewshot_examples,
)
from evaluate import emos_cross, label_consistency, score_task1_or_2, score_task3, task3_detailed_report
from inference import InferenceEngine
from postprocess import (
    generate_task1_submission,
    generate_task2_submission,
    generate_task3_submission,
    parse_pair_prediction,
    parse_single_prediction,
)

_print = print
def print(*args, **kwargs):
    _print(*args, **kwargs, flush=True)


def load_prompt(name: str) -> str:
    path = os.path.join(PROMPT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def run_task1_single(engine: InferenceEngine, prompt_template: str,
                     train_data: list[dict], test_data: list[dict],
                     label: str, eval_data: list[dict] | None = None) -> tuple[list[dict], dict]:
    print(f"\n{'='*60}")
    print(f"Task1 [{label}]")
    print(f"{'='*60}")
    print(f"  Train samples: {len(train_data)}")
    print(f"  Test samples: {len(test_data)}")

    examples = select_fewshot_examples(train_data)
    fewshot_text = build_fewshot_text(examples)

    prompts = []
    for item in test_data:
        prompt = prompt_template.replace("{examples}", fewshot_text)
        prompt = prompt.replace("{text}", item["text"])
        prompts.append(prompt)

    print(f"  Running inference on {len(prompts)} samples...")
    raw_results = engine.infer_batch(prompts)

    predictions = []
    for item, raw in zip(test_data, raw_results):
        pred = parse_single_prediction(raw, item["id"])
        predictions.append(pred)

    parse_errors = sum(1 for p in predictions if p.get("_parse_error"))
    if parse_errors:
        print(f"  Parse errors: {parse_errors}/{len(predictions)}")

    metrics = {}
    if eval_data is not None:
        eval_ids = {item["id"] for item in eval_data}
        eval_preds = [p for p in predictions if p["id"] in eval_ids]
        if eval_preds:
            y_true = []
            y_pred = []
            pred_emotions = []
            true_emotions = []
            id_to_eval = {item["id"]: item for item in eval_data}
            for p in eval_preds:
                e = id_to_eval.get(p["id"])
                if e:
                    y_true.append(e["sentiment"]["label"])
                    y_pred.append(p["sentiment"]["label"])
                    pred_emotions.append(p["emotion"])
                    true_emotions.append(e["emotion"])
            if y_true:
                metrics = score_task1_or_2(y_true, y_pred, pred_emotions, true_emotions)
                print(f"  [Eval] Macro-F1={metrics['macro_f1']} EMOS={metrics['emos']} "
                      f"Acc={metrics['accuracy']} Score={metrics['score']}")

    return predictions, metrics


def run_task1(engine: InferenceEngine, mode: str = "test") -> dict[str, dict]:
    prompt_zh = load_prompt("task1_zh.txt")
    prompt_en = load_prompt("task1_en.txt")
    results = {}

    if mode == "dev":
        zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
        zh_dev = load_jsonl(os.path.join(TASK1_DIR, "zh_dev.jsonl"))
        en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))
        en_dev = load_jsonl(os.path.join(TASK1_DIR, "en_dev.jsonl"))

        print("\n>>> Task1: ZH dev evaluation")
        zh_preds, zh_metrics = run_task1_single(engine, prompt_zh, zh_train, zh_dev, "zh", zh_dev)
        results["task1_zh"] = zh_metrics
        save_jsonl(zh_preds, os.path.join(OUTPUT_DIR, "task1_zh_dev_pred.jsonl"))

        print("\n>>> Task1: EN dev evaluation")
        en_preds, en_metrics = run_task1_single(engine, prompt_en, en_train, en_dev, "en", en_dev)
        results["task1_en"] = en_metrics
        save_jsonl(en_preds, os.path.join(OUTPUT_DIR, "task1_en_dev_pred.jsonl"))
    else:
        zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
        zh_test = load_jsonl(os.path.join(TASK1_DIR, "zh_test_public.jsonl"))
        en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))
        en_test = load_jsonl(os.path.join(TASK1_DIR, "en_test_public.jsonl"))

        print("\n>>> Task1: ZH test prediction")
        zh_preds, _ = run_task1_single(engine, prompt_zh, zh_train, zh_test, "zh")
        generate_task1_submission(zh_preds, os.path.join(OUTPUT_DIR, "task1_pred.jsonl"))
        print(f"  Submitted to {os.path.join(OUTPUT_DIR, 'task1_pred.jsonl')}")

        print("\n>>> Task1: EN test prediction")
        en_preds, _ = run_task1_single(engine, prompt_en, en_train, en_test, "en")
        en_submit_path = os.path.join(OUTPUT_DIR, "task1_en_pred.jsonl")
        generate_task1_submission(en_preds, en_submit_path)
        print(f"  Submitted to {en_submit_path}")
        results["task1_zh"] = {"score": "see leaderboard"}
        results["task1_en"] = {"score": "see leaderboard"}

    return results


def run_task2(engine: InferenceEngine, mode: str = "test") -> dict[str, dict]:
    prompt_zh2en = load_prompt("task2_zh2en.txt")
    prompt_en2zh = load_prompt("task2_en2zh.txt")
    results = {}

    zh_train = load_jsonl(os.path.join(TASK2_DIR, "train_zh.jsonl"))
    en_train = load_jsonl(os.path.join(TASK2_DIR, "train_en.jsonl"))

    if mode == "dev":
        en_dev = load_jsonl(os.path.join(TASK2_DIR, "dev_en.jsonl"))
        zh_dev = load_jsonl(os.path.join(TASK2_DIR, "dev_zh.jsonl"))

        print("\n>>> Task2: ZH→EN dev")
        fewshot = build_fewshot_crosslingual(zh_train)
        prompts = []
        for item in en_dev:
            p = prompt_zh2en.replace("{examples}", fewshot)
            p = p.replace("{text}", item["text"])
            prompts.append(p)
        raw = engine.infer_batch(prompts)
        zh2en_preds = [parse_single_prediction(r, en_dev[i]["id"]) for i, r in enumerate(raw)]
        y_true = [item["sentiment"]["label"] for item in en_dev]
        y_pred = [p["sentiment"]["label"] for p in zh2en_preds]
        true_em = [item["emotion"] for item in en_dev]
        pred_em = [p["emotion"] for p in zh2en_preds]
        metrics = score_task1_or_2(y_true, y_pred, pred_em, true_em)
        results["task2_zh2en"] = metrics
        print(f"  [ZH→EN Eval] Macro-F1={metrics['macro_f1']} EMOS={metrics['emos']} Score={metrics['score']}")
        save_jsonl(zh2en_preds, os.path.join(OUTPUT_DIR, "task2_zh2en_dev_pred.jsonl"))

        print("\n>>> Task2: EN→ZH dev")
        fewshot = build_fewshot_crosslingual(en_train)
        prompts = []
        for item in zh_dev:
            p = prompt_en2zh.replace("{examples}", fewshot)
            p = p.replace("{text}", item["text"])
            prompts.append(p)
        raw = engine.infer_batch(prompts)
        en2zh_preds = [parse_single_prediction(r, zh_dev[i]["id"]) for i, r in enumerate(raw)]
        y_true = [item["sentiment"]["label"] for item in zh_dev]
        y_pred = [p["sentiment"]["label"] for p in en2zh_preds]
        true_em = [item["emotion"] for item in zh_dev]
        pred_em = [p["emotion"] for p in en2zh_preds]
        metrics = score_task1_or_2(y_true, y_pred, pred_em, true_em)
        results["task2_en2zh"] = metrics
        print(f"  [EN→ZH Eval] Macro-F1={metrics['macro_f1']} EMOS={metrics['emos']} Score={metrics['score']}")
        save_jsonl(en2zh_preds, os.path.join(OUTPUT_DIR, "task2_en2zh_dev_pred.jsonl"))
    else:
        en_test = load_jsonl(os.path.join(TASK2_DIR, "test_en_public.jsonl"))
        zh_test = load_jsonl(os.path.join(TASK2_DIR, "test_zh_public.jsonl"))

        print("\n>>> Task2: ZH→EN test")
        fewshot = build_fewshot_crosslingual(zh_train)
        prompts = []
        for item in en_test:
            p = prompt_zh2en.replace("{examples}", fewshot)
            p = p.replace("{text}", item["text"])
            prompts.append(p)
        raw = engine.infer_batch(prompts)
        zh2en_preds = [parse_single_prediction(r, en_test[i]["id"]) for i, r in enumerate(raw)]
        generate_task2_submission(zh2en_preds, os.path.join(OUTPUT_DIR, "task2_zh2en_pred.jsonl"))

        print("\n>>> Task2: EN→ZH test")
        fewshot = build_fewshot_crosslingual(en_train)
        prompts = []
        for item in zh_test:
            p = prompt_en2zh.replace("{examples}", fewshot)
            p = p.replace("{text}", item["text"])
            prompts.append(p)
        raw = engine.infer_batch(prompts)
        en2zh_preds = [parse_single_prediction(r, zh_test[i]["id"]) for i, r in enumerate(raw)]
        generate_task2_submission(en2zh_preds, os.path.join(OUTPUT_DIR, "task2_en2zh_pred.jsonl"))
        results["task2_zh2en"] = {"score": "see leaderboard"}
        results["task2_en2zh"] = {"score": "see leaderboard"}

    return results


def run_task3(engine: InferenceEngine, mode: str = "test",
              labeled_pairs: list[dict] | None = None) -> tuple[list[dict], dict]:
    prompt = load_prompt("task3_pair.txt")

    has_labels = labeled_pairs is not None
    if has_labels:
        pairs = labeled_pairs
        pair_label = "dev (labeled)"
        zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
        en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))
    else:
        pairs = load_jsonl(os.path.join(TASK3_DIR, "test_pairs_public.jsonl"))
        pair_label = "dev (no labels)"
        zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
        en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))

    zh_examples = select_fewshot_examples(zh_train)
    en_examples = select_fewshot_examples(en_train)

    all_fewshot: list[dict] = []
    for label in ["positive", "neutral", "negative"]:
        zh_items = zh_examples.get(label, [])
        en_items = en_examples.get(label, [])
        for i in range(min(len(zh_items), len(en_items))):
            all_fewshot.append({
                "zh": zh_items[i]["text"],
                "en": en_items[i]["text"],
                "zh_label": zh_items[i]["sentiment"]["label"],
                "zh_emotion": zh_items[i]["emotion"],
                "en_label": en_items[i]["sentiment"]["label"],
                "en_emotion": en_items[i]["emotion"],
            })

    fewshot_lines = []
    for ex in all_fewshot:
        zh_em = json.dumps(ex["zh_emotion"], ensure_ascii=False)
        en_em = json.dumps(ex["en_emotion"], ensure_ascii=False)
        fewshot_lines.append(
            f"中文: {ex['zh']}\n"
            f"英文: {ex['en']}\n"
            f"输出: {{\"zh\": {{\"sentiment\": {{\"label\": \"{ex['zh_label']}\"}}, "
            f"\"emotion\": {zh_em}}}, "
            f"\"en\": {{\"sentiment\": {{\"label\": \"{ex['en_label']}\"}}, "
            f"\"emotion\": {en_em}}}}}"
        )
    fewshot_text = "\n\n".join(fewshot_lines)

    print(f"\n{'='*60}")
    print(f"Task3 ({pair_label}: {len(pairs)} pairs)")
    print(f"{'='*60}")

    prompts = []
    for item in pairs:
        p = prompt.replace("{examples}", fewshot_text)
        p = p.replace("{zh_text}", item["zh"]["text"])
        p = p.replace("{en_text}", item["en"]["text"])
        prompts.append(p)

    print(f"  Running inference on {len(prompts)} pairs...")
    raw_results = engine.infer_batch(prompts)

    predictions = []
    for item, raw in zip(pairs, raw_results):
        pred = parse_pair_prediction(raw, item["id"])
        predictions.append(pred)

    parse_errors = sum(1 for p in predictions if p.get("_parse_error"))
    if parse_errors:
        print(f"  Parse errors: {parse_errors}/{len(predictions)}")

    if has_labels:
        zh_true_labels = [item["zh"]["sentiment"]["label"] for item in pairs]
        en_true_labels = [item["en"]["sentiment"]["label"] for item in pairs]
        zh_true_emotions = [item["zh"]["emotion"] for item in pairs]
        en_true_emotions = [item["en"]["emotion"] for item in pairs]

        metrics = score_task3(predictions, zh_true_labels, en_true_labels,
                              zh_true_emotions, en_true_emotions)
        report = task3_detailed_report(predictions, zh_true_labels, en_true_labels,
                                       zh_true_emotions, en_true_emotions)
        report_path = os.path.join(OUTPUT_DIR, "task3_dev_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"  [Eval] LabelConsistency={metrics['label_consistency']} "
              f"EMOS_cross={metrics['emos_cross']} "
              f"CorrectnessAnchor={metrics['correctness_anchor']} "
              f"Score={metrics['score']}")
        print(f"  Detailed report saved to {report_path}")
    elif mode == "dev":
        zh_labels = [p["zh"]["sentiment"]["label"] for p in predictions]
        en_labels = [p["en"]["sentiment"]["label"] for p in predictions]
        zh_emotions = [p["zh"]["emotion"] for p in predictions]
        en_emotions = [p["en"]["emotion"] for p in predictions]

        lc = label_consistency(zh_labels, en_labels)
        ec = emos_cross(zh_emotions, en_emotions)
        print(f"  [Eval] LabelConsistency={lc:.4f} EMOS_cross={ec:.4f} (CorrectnessAnchor=N/A)")

        metrics = {
            "label_consistency": round(lc, 4),
            "emos_cross": round(ec, 4),
            "correctness_anchor": "N/A",
            "note": "No ground truth available for test pairs",
        }
    elif mode == "test":
        generate_task3_submission(predictions, os.path.join(OUTPUT_DIR, "task3_pred.jsonl"))
        metrics = {"score": "see leaderboard"}

    save_jsonl(predictions, os.path.join(OUTPUT_DIR, "task3_predictions.jsonl"))
    return predictions, metrics


def main():
    import datetime

    parser = argparse.ArgumentParser(description="Track-A Pipeline (No Fine-tuning)")
    parser.add_argument("--mode", choices=["dev", "test"], default="dev",
                        help="dev=evaluate on dev set, test=generate submission files")
    parser.add_argument("--task", choices=["task1", "task2", "task3", "all"],
                        default="all")
    parser.add_argument("--model", default=None,
                        help="Model name (default from config)")
    parser.add_argument("--api-key", default=None,
                        help="API key (overrides env var)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    engine = InferenceEngine(api_key=args.api_key)
    if args.model:
        engine.model = args.model

    results: dict[str, dict] = {}
    model_used = engine.model

    if args.task in ("task1", "all"):
        results.update(run_task1(engine, args.mode))
    if args.task in ("task2", "all"):
        results.update(run_task2(engine, args.mode))
    if args.task in ("task3", "all"):
        if args.mode == "dev":
            labeled_pairs = build_labeled_pairs(
                os.path.join(TASK1_DIR, "zh_dev.jsonl"),
                os.path.join(TASK1_DIR, "en_dev.jsonl"),
            )
            _, t3_metrics = run_task3(engine, args.mode, labeled_pairs=labeled_pairs)
        else:
            _, t3_metrics = run_task3(engine, args.mode)
        results["task3"] = t3_metrics

    results_json = {
        "timestamp": datetime.datetime.now().isoformat(),
        "mode": args.mode,
        "model": model_used,
        "tasks": results,
    }
    results_path = os.path.join(OUTPUT_DIR, "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_json, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {results_path}")

    print(f"\nAll done. Output saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
