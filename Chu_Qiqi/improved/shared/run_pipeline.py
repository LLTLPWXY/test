import argparse
import collections
import copy
import json
import os
import statistics
import sys

from config import (
    EMOTION_KEYS,
    PROMPT_DIR,
    SENTIMENT_LABELS,
    TASK1_DIR,
    TASK2_DIR,
    TASK3_DIR,
)
import config
from data_utils import (
    build_fewshot_contrastive,
    build_fewshot_text,
    build_labeled_pairs,
    build_real_pairs_fewshot,
    load_jsonl,
    save_jsonl,
    select_fewshot_book_diverse,
    select_fewshot_contrastive,
    select_fewshot_emotion_aligned,
    select_fewshot_examples,
    select_fewshot_for_book,
    select_fewshot_label_stratified,
)
from evaluate import (
    compute_transfer_gap,
    emos_cross,
    label_consistency,
    score_task1_or_2,
    score_task3,
    task3_detailed_report,
)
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


def _aggregate_single_votes(votes: list[dict]) -> dict:
    labels = [v["sentiment"]["label"] for v in votes]
    points = [v["sentiment"].get("point", 0) for v in votes
              if v["sentiment"].get("point") is not None]
    label_counts = collections.Counter(labels)
    majority = label_counts.most_common()
    if len(majority) > 1 and majority[0][1] == majority[1][1]:
        final_label = "neutral"
    else:
        final_label = majority[0][0]
    final_point = statistics.median(points) if points else 0.0
    emo_keys = votes[0]["emotion"].keys()
    final_emotion = {}
    for k in emo_keys:
        vals = [v["emotion"].get(k, 0) for v in votes]
        final_emotion[k] = sum(vals) / len(vals)
    return {"sentiment": {"label": final_label, "point": final_point}, "emotion": final_emotion}


def _aggregate_pair_votes(votes: list[dict]) -> dict:
    zh_votes = [v["zh"] for v in votes]
    en_votes = [v["en"] for v in votes]
    zh_agg = _aggregate_single_votes(zh_votes)
    en_agg = _aggregate_single_votes(en_votes)
    return {"zh": {"sentiment": zh_agg["sentiment"], "emotion": zh_agg["emotion"]},
            "en": {"sentiment": en_agg["sentiment"], "emotion": en_agg["emotion"]}}


def load_prompt(name: str) -> str:
    path = os.path.join(PROMPT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def run_task1_single(engine: InferenceEngine, prompt_template: str,
                     train_data: list[dict], test_data: list[dict],
                     label: str, eval_data: list[dict] | None = None,
                     fs_strategy: str = "random", num_votes: int = 1) -> tuple[list[dict], dict]:
    print(f"\n{'='*60}")
    print(f"Task1 [{label}]  fs={fs_strategy}  votes={num_votes}")
    print(f"{'='*60}")
    print(f"  Train samples: {len(train_data)}")
    print(f"  Test samples: {len(test_data)}")

    if fs_strategy == "emotion_match":
        examples = select_fewshot_emotion_aligned(train_data)
    elif fs_strategy == "book_diverse":
        examples = select_fewshot_book_diverse(train_data)
    elif fs_strategy == "label_stratified":
        examples = select_fewshot_label_stratified(train_data)
    elif fs_strategy == "contrastive":
        examples = select_fewshot_contrastive(train_data)
    elif fs_strategy == "per_book_adaptive":
        pass
    else:
        examples = select_fewshot_examples(train_data)

    if fs_strategy == "per_book_adaptive":
        prompts = []
        for item in test_data:
            examples = select_fewshot_for_book(train_data, item["source_book"])
            fewshot_text = build_fewshot_text(examples)
            prompt = prompt_template.replace("{examples}", fewshot_text)
            prompt = prompt.replace("{text}", item["text"])
            prompts.append(prompt)
    else:
        fewshot_text = build_fewshot_contrastive(examples) if fs_strategy == "contrastive" else build_fewshot_text(examples)

        prompts = []
        for item in test_data:
            prompt = prompt_template.replace("{examples}", fewshot_text)
            prompt = prompt.replace("{text}", item["text"])
            prompts.append(prompt)

    print(f"  Running inference on {len(prompts)} samples...")
    raw_results = engine.infer_batch(prompts)

    all_raws = [raw_results]
    for v in range(num_votes - 1):
        print(f"  Vote {v + 2}/{num_votes}...")
        all_raws.append(engine.infer_batch(prompts))

    predictions = []
    for i, item in enumerate(test_data):
        if num_votes > 1:
            votes = [parse_single_prediction(all_raws[v][i], item["id"]) for v in range(num_votes)]
            agg = _aggregate_single_votes(votes)
            pred = {"id": item["id"],
                    "sentiment": agg["sentiment"],
                    "emotion": agg["emotion"],
                    "_raw": json.dumps([v.get("_raw", "") for v in votes])}
        else:
            pred = parse_single_prediction(raw_results[i], item["id"])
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
            pred_points = []
            true_points = []
            id_to_eval = {item["id"]: item for item in eval_data}
            for p in eval_preds:
                e = id_to_eval.get(p["id"])
                if e:
                    y_true.append(e["sentiment"]["label"])
                    y_pred.append(p["sentiment"]["label"])
                    pred_emotions.append(p["emotion"])
                    true_emotions.append(e["emotion"])
                    true_points.append(e["sentiment"]["point"])
                    pp = p["sentiment"].get("point")
                    pred_points.append(float(pp) if pp is not None else 0.0)
            if y_true:
                metrics = score_task1_or_2(y_true, y_pred, pred_emotions, true_emotions,
                                            pred_points, true_points)
                print(f"  [Eval] Macro-F1={metrics['macro_f1']} EMOS={metrics['emos']} "
                      f"Acc={metrics['accuracy']} Score={metrics['score']}")
                if "mae_point" in metrics:
                    print(f"  [Diagnostics] MAE_point={metrics['mae_point']} "
                          f"Pearson_point={metrics['pearson_point']}")

    return predictions, metrics


def run_task1(engine: InferenceEngine, mode: str = "test",
              fs_strategy: str = "random", limit: int = 0,
              prompt_set: str = "default", num_votes: int = 1) -> dict[str, dict]:
    prompt_suffix = f"_{prompt_set}" if prompt_set != "default" else ""
    prompt_zh = load_prompt(f"task1_zh{prompt_suffix}.txt")
    prompt_en = load_prompt(f"task1_en{prompt_suffix}.txt")
    results = {}

    if mode == "dev":
        zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
        zh_dev = load_jsonl(os.path.join(TASK1_DIR, "zh_dev.jsonl"))
        en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))
        en_dev = load_jsonl(os.path.join(TASK1_DIR, "en_dev.jsonl"))

        if limit > 0:
            zh_dev = zh_dev[:limit]
            en_dev = en_dev[:limit]

        print("\n>>> Task1: ZH dev evaluation")
        zh_preds, zh_metrics = run_task1_single(engine, prompt_zh, zh_train, zh_dev,
                                                 "zh", zh_dev, fs_strategy, num_votes)
        results["task1_zh"] = zh_metrics
        save_jsonl(zh_preds, os.path.join(config.output_dir(), "task1_zh_dev_pred.jsonl"))

        print("\n>>> Task1: EN dev evaluation")
        en_preds, en_metrics = run_task1_single(engine, prompt_en, en_train, en_dev,
                                                 "en", en_dev, fs_strategy, num_votes)
        results["task1_en"] = en_metrics
        save_jsonl(en_preds, os.path.join(config.output_dir(), "task1_en_dev_pred.jsonl"))
    else:
        zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
        zh_test = load_jsonl(os.path.join(TASK1_DIR, "zh_test_public.jsonl"))
        en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))
        en_test = load_jsonl(os.path.join(TASK1_DIR, "en_test_public.jsonl"))

        if limit > 0:
            zh_test = zh_test[:limit]
            en_test = en_test[:limit]

        print("\n>>> Task1: ZH test prediction")
        zh_out = os.path.join(config.output_dir(), "task1_pred.jsonl")
        if os.path.exists(zh_out):
            print(f"  [SKIP] {zh_out} already exists")
        else:
            zh_preds, _ = run_task1_single(engine, prompt_zh, zh_train, zh_test, "zh",
                                           fs_strategy=fs_strategy, num_votes=num_votes)
            generate_task1_submission(zh_preds, zh_out)
            print(f"  Submitted to {zh_out}")

        print("\n>>> Task1: EN test prediction")
        en_out = os.path.join(config.output_dir(), "task1_en_pred.jsonl")
        if os.path.exists(en_out):
            print(f"  [SKIP] {en_out} already exists")
        else:
            en_preds, _ = run_task1_single(engine, prompt_en, en_train, en_test, "en",
                                           fs_strategy=fs_strategy, num_votes=num_votes)
            generate_task1_submission(en_preds, en_out)
            print(f"  Submitted to {en_out}")
        results["task1_zh"] = {"score": "see leaderboard"}
        results["task1_en"] = {"score": "see leaderboard"}

    return results
def run_task2(engine: InferenceEngine, mode: str = "test",
              fs_strategy: str = "random", limit: int = 0,
              prompt_set: str = "default", num_votes: int = 1) -> dict[str, dict]:
    prompt_suffix = f"_{prompt_set}" if prompt_set != "default" else ""
    prompt_zh2en = load_prompt(f"task2_zh2en{prompt_suffix}.txt")
    prompt_en2zh = load_prompt(f"task2_en2zh{prompt_suffix}.txt")
    results = {}

    zh_train = load_jsonl(os.path.join(TASK2_DIR, "train_zh.jsonl"))
    en_train = load_jsonl(os.path.join(TASK2_DIR, "train_en.jsonl"))

    if mode == "dev":
        en_dev = load_jsonl(os.path.join(TASK2_DIR, "dev_en.jsonl"))
        zh_dev = load_jsonl(os.path.join(TASK2_DIR, "dev_zh.jsonl"))

        if limit > 0:
            en_dev = en_dev[:limit]
            zh_dev = zh_dev[:limit]

        if fs_strategy == "emotion_match":
            zh_examples = select_fewshot_emotion_aligned(zh_train)
        elif fs_strategy == "book_diverse":
            zh_examples = select_fewshot_book_diverse(zh_train)
        elif fs_strategy == "label_stratified":
            zh_examples = select_fewshot_label_stratified(zh_train)
        elif fs_strategy == "contrastive":
            zh_examples = select_fewshot_contrastive(zh_train)
        else:
            zh_examples = select_fewshot_examples(zh_train)

        print("\n>>> Task2: ZH→EN dev")
        if fs_strategy == "per_book_adaptive":
            prompts = []
            for item in en_dev:
                examples = select_fewshot_for_book(zh_train, item["source_book"])
                fewshot = build_fewshot_text(examples)
                p = prompt_zh2en.replace("{examples}", fewshot)
                p = p.replace("{text}", item["text"])
                prompts.append(p)
        else:
            fewshot = build_fewshot_contrastive(zh_examples) if fs_strategy == "contrastive" else build_fewshot_text(zh_examples)
            prompts = []
            for item in en_dev:
                p = prompt_zh2en.replace("{examples}", fewshot)
                p = p.replace("{text}", item["text"])
                prompts.append(p)
        raw = engine.infer_batch(prompts)

        all_raws = [raw]
        for v in range(num_votes - 1):
            print(f"  Vote {v + 2}/{num_votes}...")
            all_raws.append(engine.infer_batch(prompts))

        zh2en_preds = []
        for i in range(len(en_dev)):
            if num_votes > 1:
                votes = [parse_single_prediction(all_raws[v][i], en_dev[i]["id"]) for v in range(num_votes)]
                agg = _aggregate_single_votes(votes)
                zh2en_preds.append({"id": en_dev[i]["id"],
                                    "sentiment": agg["sentiment"],
                                    "emotion": agg["emotion"],
                                    "_raw": json.dumps([v.get("_raw", "") for v in votes])})
            else:
                zh2en_preds.append(parse_single_prediction(raw[i], en_dev[i]["id"]))

        y_true = [item["sentiment"]["label"] for item in en_dev]
        y_pred = [p["sentiment"]["label"] for p in zh2en_preds]
        true_em = [item["emotion"] for item in en_dev]
        pred_em = [p["emotion"] for p in zh2en_preds]
        true_pts = [item["sentiment"]["point"] for item in en_dev]
        pred_pts = [float(p["sentiment"].get("point", 0) or 0) for p in zh2en_preds]
        metrics = score_task1_or_2(y_true, y_pred, pred_em, true_em, pred_pts, true_pts)
        results["task2_zh2en"] = metrics
        print(f"  [ZH→EN Eval] Macro-F1={metrics['macro_f1']} EMOS={metrics['emos']} Score={metrics['score']}")
        save_jsonl(zh2en_preds, os.path.join(config.output_dir(), "task2_zh2en_dev_pred.jsonl"))

        if fs_strategy == "emotion_match":
            en_examples = select_fewshot_emotion_aligned(en_train)
        elif fs_strategy == "book_diverse":
            en_examples = select_fewshot_book_diverse(en_train)
        elif fs_strategy == "label_stratified":
            en_examples = select_fewshot_label_stratified(en_train)
        elif fs_strategy == "contrastive":
            en_examples = select_fewshot_contrastive(en_train)
        else:
            en_examples = select_fewshot_examples(en_train)

        print("\n>>> Task2: EN→ZH dev")
        if fs_strategy == "per_book_adaptive":
            prompts = []
            for item in zh_dev:
                examples = select_fewshot_for_book(en_train, item["source_book"])
                fewshot = build_fewshot_text(examples)
                p = prompt_en2zh.replace("{examples}", fewshot)
                p = p.replace("{text}", item["text"])
                prompts.append(p)
        else:
            fewshot = build_fewshot_contrastive(en_examples) if fs_strategy == "contrastive" else build_fewshot_text(en_examples)
            prompts = []
            for item in zh_dev:
                p = prompt_en2zh.replace("{examples}", fewshot)
                p = p.replace("{text}", item["text"])
                prompts.append(p)
        raw = engine.infer_batch(prompts)

        all_raws = [raw]
        for v in range(num_votes - 1):
            print(f"  Vote {v + 2}/{num_votes}...")
            all_raws.append(engine.infer_batch(prompts))

        en2zh_preds = []
        for i in range(len(zh_dev)):
            if num_votes > 1:
                votes = [parse_single_prediction(all_raws[v][i], zh_dev[i]["id"]) for v in range(num_votes)]
                agg = _aggregate_single_votes(votes)
                en2zh_preds.append({"id": zh_dev[i]["id"],
                                    "sentiment": agg["sentiment"],
                                    "emotion": agg["emotion"],
                                    "_raw": json.dumps([v.get("_raw", "") for v in votes])})
            else:
                en2zh_preds.append(parse_single_prediction(raw[i], zh_dev[i]["id"]))

        y_true = [item["sentiment"]["label"] for item in zh_dev]
        y_pred = [p["sentiment"]["label"] for p in en2zh_preds]
        true_em = [item["emotion"] for item in zh_dev]
        pred_em = [p["emotion"] for p in en2zh_preds]
        true_pts = [item["sentiment"]["point"] for item in zh_dev]
        pred_pts = [float(p["sentiment"].get("point", 0) or 0) for p in en2zh_preds]
        metrics = score_task1_or_2(y_true, y_pred, pred_em, true_em, pred_pts, true_pts)
        results["task2_en2zh"] = metrics
        print(f"  [EN→ZH Eval] Macro-F1={metrics['macro_f1']} EMOS={metrics['emos']} Score={metrics['score']}")
        save_jsonl(en2zh_preds, os.path.join(config.output_dir(), "task2_en2zh_dev_pred.jsonl"))
    else:
        en_test = load_jsonl(os.path.join(TASK2_DIR, "test_en_public.jsonl"))
        zh_test = load_jsonl(os.path.join(TASK2_DIR, "test_zh_public.jsonl"))

        if limit > 0:
            en_test = en_test[:limit]
            zh_test = zh_test[:limit]

        if fs_strategy in ("emotion_match", "book_diverse", "label_stratified", "contrastive"):
            zh_examples = (
                select_fewshot_book_diverse(zh_train) if fs_strategy == "book_diverse"
                else select_fewshot_contrastive(zh_train) if fs_strategy == "contrastive"
                else select_fewshot_label_stratified(zh_train) if fs_strategy == "label_stratified"
                else select_fewshot_emotion_aligned(zh_train)
            )
        else:
            zh_examples = select_fewshot_examples(zh_train)

        print("\n>>> Task2: ZH→EN test")
        zh2en_out = os.path.join(config.output_dir(), "task2_zh2en_pred.jsonl")
        if os.path.exists(zh2en_out):
            print(f"  [SKIP] {zh2en_out} already exists")
        else:
            fewshot = build_fewshot_text(zh_examples)
            prompts = []
            for item in en_test:
                p = prompt_zh2en.replace("{examples}", fewshot)
                p = p.replace("{text}", item["text"])
                prompts.append(p)
            raw = engine.infer_batch(prompts)
            zh2en_preds = [parse_single_prediction(r, en_test[i]["id"]) for i, r in enumerate(raw)]
            generate_task2_submission(zh2en_preds, zh2en_out)

        if fs_strategy in ("emotion_match", "book_diverse", "label_stratified", "contrastive"):
            en_examples = (
                select_fewshot_book_diverse(en_train) if fs_strategy == "book_diverse"
                else select_fewshot_contrastive(en_train) if fs_strategy == "contrastive"
                else select_fewshot_label_stratified(en_train) if fs_strategy == "label_stratified"
                else select_fewshot_emotion_aligned(en_train)
            )
        else:
            en_examples = select_fewshot_examples(en_train)

        print("\n>>> Task2: EN→ZH test")
        en2zh_out = os.path.join(config.output_dir(), "task2_en2zh_pred.jsonl")
        if os.path.exists(en2zh_out):
            print(f"  [SKIP] {en2zh_out} already exists")
        else:
            fewshot = build_fewshot_text(en_examples)
            prompts = []
            for item in zh_test:
                p = prompt_en2zh.replace("{examples}", fewshot)
                p = p.replace("{text}", item["text"])
                prompts.append(p)
            raw = engine.infer_batch(prompts)
            en2zh_preds = [parse_single_prediction(r, zh_test[i]["id"]) for i, r in enumerate(raw)]
            generate_task2_submission(en2zh_preds, en2zh_out)
        results["task2_zh2en"] = {"score": "see leaderboard"}
        results["task2_en2zh"] = {"score": "see leaderboard"}

    return results


def run_task3(engine: InferenceEngine, mode: str = "test",
              fs_strategy: str = "random", limit: int = 0,
              prompt_set: str = "default", num_votes: int = 1) -> tuple[list[dict], dict]:
    prompt_suffix = f"_{prompt_set}" if prompt_set != "default" else ""
    prompt = load_prompt(f"task3_pair{prompt_suffix}.txt")

    zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
    en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))

    if mode == "dev":
        pairs = build_labeled_pairs(
            os.path.join(TASK1_DIR, "zh_dev.jsonl"),
            os.path.join(TASK1_DIR, "en_dev.jsonl"),
        )
        pair_label = "dev (labeled)"
        has_labels = True
    else:
        pairs = load_jsonl(os.path.join(TASK3_DIR, "test_pairs_public.jsonl"))
        pair_label = "test (no labels)"
        has_labels = False

    if limit > 0:
        pairs = pairs[:limit]

    if mode == "test":
        t3_out = os.path.join(config.output_dir(), "task3_pred.jsonl")
        if os.path.exists(t3_out):
            print(f"\n>>> Task3: [SKIP] {t3_out} already exists")
            return load_jsonl(t3_out), {"score": "see leaderboard"}

    if fs_strategy == "pair_real":
        fewshot_text = build_real_pairs_fewshot(zh_train, en_train)
    elif fs_strategy == "contrastive":
        zh_examples = select_fewshot_contrastive(zh_train)
        en_examples = select_fewshot_contrastive(en_train)
        fewshot_pairs = []
        for label in SENTIMENT_LABELS:
            zh_items = zh_examples.get(label, [])
            en_items = en_examples.get(label, [])
            for i in range(min(len(zh_items), len(en_items))):
                fewshot_pairs.append({
                    "zh": zh_items[i]["text"],
                    "en": en_items[i]["text"],
                    "zh_label": zh_items[i]["sentiment"]["label"],
                    "zh_emotion": zh_items[i]["emotion"],
                    "en_label": en_items[i]["sentiment"]["label"],
                    "en_emotion": en_items[i]["emotion"],
                })
        fewshot_lines = []
        for ex in fewshot_pairs:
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
    else:
        if fs_strategy == "emotion_match":
            zh_examples = select_fewshot_emotion_aligned(zh_train)
            en_examples = select_fewshot_emotion_aligned(en_train)
        elif fs_strategy == "book_diverse":
            zh_examples = select_fewshot_book_diverse(zh_train)
            en_examples = select_fewshot_book_diverse(en_train)
        elif fs_strategy == "label_stratified":
            zh_examples = select_fewshot_label_stratified(zh_train)
            en_examples = select_fewshot_label_stratified(en_train)
        elif fs_strategy == "per_book_adaptive":
            zh_examples = select_fewshot_book_diverse(zh_train)
            en_examples = select_fewshot_book_diverse(en_train)
        else:
            zh_examples = select_fewshot_examples(zh_train)
            en_examples = select_fewshot_examples(en_train)

        all_fewshot: list[dict] = []
        for label in SENTIMENT_LABELS:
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
    print(f"Task3 ({pair_label}: {len(pairs)} pairs)  fs={fs_strategy}  votes={num_votes}")
    print(f"{'='*60}")

    prompts = []
    for item in pairs:
        p = prompt.replace("{examples}", fewshot_text)
        p = p.replace("{zh_text}", item["zh"]["text"])
        p = p.replace("{en_text}", item["en"]["text"])
        prompts.append(p)

    print(f"  Running inference on {len(prompts)} pairs...")
    raw_results = engine.infer_batch(prompts)

    all_raws = [raw_results]
    for v in range(num_votes - 1):
        print(f"  Vote {v + 2}/{num_votes}...")
        all_raws.append(engine.infer_batch(prompts))

    predictions = []
    for i, item in enumerate(pairs):
        if num_votes > 1:
            votes = [parse_pair_prediction(all_raws[v][i], item["id"]) for v in range(num_votes)]
            agg = _aggregate_pair_votes(votes)
            pred = {"id": item["id"],
                    "zh": agg["zh"],
                    "en": agg["en"],
                    "_raw": json.dumps([v.get("_raw", "") for v in votes])}
        else:
            pred = parse_pair_prediction(raw_results[i], item["id"])
        predictions.append(pred)

    parse_errors = sum(1 for p in predictions if p.get("_parse_error"))
    if parse_errors:
        print(f"  Parse errors: {parse_errors}/{len(predictions)}")

    if has_labels:
        zh_true_labels = [item["zh"]["sentiment"]["label"] for item in pairs]
        en_true_labels = [item["en"]["sentiment"]["label"] for item in pairs]
        zh_true_emotions = [item["zh"]["emotion"] for item in pairs]
        en_true_emotions = [item["en"]["emotion"] for item in pairs]
        zh_true_points = [item["zh"]["sentiment"]["point"] for item in pairs]
        en_true_points = [item["en"]["sentiment"]["point"] for item in pairs]

        metrics = score_task3(predictions, zh_true_labels, en_true_labels,
                              zh_true_emotions, en_true_emotions,
                              zh_true_points, en_true_points)
        report = task3_detailed_report(predictions, zh_true_labels, en_true_labels,
                                       zh_true_emotions, en_true_emotions)
        report_path = os.path.join(config.output_dir(), "task3_dev_report.json")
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
        generate_task3_submission(predictions, os.path.join(config.output_dir(), "task3_pred.jsonl"))
        metrics = {"score": "see leaderboard"}

    save_jsonl(predictions, os.path.join(config.output_dir(), "task3_predictions.jsonl"))
    return predictions, metrics


def _load_existing_results() -> dict:
    results_path = os.path.join(config.output_dir(), "results.json")
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        return existing.get("tasks", {})
    return {}


def main(default_fs_strategy: str = "random", default_num_votes: int = 1,
         default_prompt_set: str = "default"):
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
    parser.add_argument("--fs-strategy", default=default_fs_strategy,
                        choices=["random", "emotion_match", "book_diverse", "pair_real", "contrastive",
                                 "label_stratified", "per_book_adaptive"],
                        help="Few-shot selection strategy")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit test samples to first N (0=all)")
    parser.add_argument("--num-votes", type=int, default=default_num_votes,
                        help="Number of inference votes for self-consistency (1=single)")
    parser.add_argument("--prompt-set", type=str, default=default_prompt_set,
                        help="Prompt variant set (e.g. 'consistency')")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from existing run directory (path relative to output/runs/)")
    args = parser.parse_args()

    if args.resume:
        resume_path = os.path.join(config._RUNS_ROOT, args.resume)
        if os.path.isdir(resume_path):
            config.set_output_dir(resume_path)
            os.makedirs(config.output_dir(), exist_ok=True)
        else:
            print(f"ERROR: resume directory not found: {resume_path}")
            sys.exit(1)
    else:
        config.make_run_dir(args.fs_strategy, args.limit, args.prompt_set)

    engine = InferenceEngine(api_key=args.api_key)
    if args.model:
        engine.model = args.model

    existing = _load_existing_results() if args.task != "all" or args.resume else {}
    results: dict[str, dict] = dict(existing)
    model_used = engine.model
    fs_strategy = args.fs_strategy

    if args.task in ("task1", "all"):
        results.update(run_task1(engine, args.mode, fs_strategy,
                                 limit=args.limit,
                                 prompt_set=args.prompt_set,
                                 num_votes=args.num_votes))
    if args.task in ("task2", "all"):
        results.update(run_task2(engine, args.mode, fs_strategy,
                                 limit=args.limit,
                                 prompt_set=args.prompt_set,
                                 num_votes=args.num_votes))
    if args.task in ("task3", "all"):
        _, t3_metrics = run_task3(engine, args.mode, fs_strategy,
                                  limit=args.limit,
                                  prompt_set=args.prompt_set,
                                  num_votes=args.num_votes)
        results["task3"] = t3_metrics

    task1_metrics = {k: v for k, v in results.items() if k in ("task1_zh", "task1_en")}
    task2_metrics = {k: v for k, v in results.items() if k in ("task2_zh2en", "task2_en2zh")}
    transfer_gap = compute_transfer_gap(task1_metrics, task2_metrics) if task1_metrics and task2_metrics else {}

    results_json = {
        "timestamp": datetime.datetime.now().isoformat(),
        "mode": args.mode,
        "model": model_used,
        "fs_strategy": fs_strategy,
        "prompt_set": args.prompt_set,
        "num_votes": args.num_votes,
        "limit": args.limit,
        "tasks": results,
    }
    if transfer_gap:
        results_json["transfer_gap"] = transfer_gap

    results_path = os.path.join(config.output_dir(), "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_json, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {results_path}")

    print(f"\nAll done. Output saved to {config.output_dir()}")
