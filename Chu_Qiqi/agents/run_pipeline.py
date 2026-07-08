import argparse
import datetime
import gc
import json
import os
import re
import sys
import time
import traceback
import uuid
from typing import Any

import numpy as np

from langchain_openai import ChatOpenAI

from config import (
    AGENT_REFRESH_INTERVAL,
    API_KEY, BASE_URL, EMOTION_KEYS, FEWSHOT_N_PER_LABEL,
    MODEL_NAME, OUTPUT_DIR, SENTIMENT_LABELS, TASK1_DIR,
    TASK2_DIR, TASK3_DIR, TEMPERATURE, MAX_TOKENS,
)
from context.book_knowledge import BOOK_KNOWLEDGE, Genre
from context.genre_calibration import GENRE_PRIORS
from context.stratified_fewshot import (
    StratifiedFewShot, format_fewshot_text, format_pair_fewshot_text,
)
from context.divergence_heuristic import prefilter_pair

from skills import reset_state, get_state
from skills.classical_comprehension import classical_comprehension_func
from skills.imagery_extraction import imagery_extraction_func
from skills.emotion_inference import emotion_inference_func
from orchestrator import (
    ContextHolder, SampleContext, build_sample_context,
    extract_token_usage, extract_final_answer,
)
from cost_tracker import CostTracker, CostReport, ToolCallRecord
from checkpoint import (
    load_ids, save_id, append_pred, load_all_preds, reset_checkpoint,
)

_print = print
def print(*args, **kwargs):
    _print(*args, **kwargs, flush=True)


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


# ─── Post-processing ───────────────────────────────────────────

def extract_json(text: str) -> dict | None:
    if not text:
        return None
    text = text.strip()
    for pattern in [r"```json\s*(.*?)\s*```", r"```\s*(.*?)\s*```"]:
        m = re.search(pattern, text, re.DOTALL)
        if m:
            text = m.group(1).strip()
            break
    text = text.strip()
    if text.startswith("{"):
        for end in range(len(text) - 1, -1, -1):
            if text[end] == "}":
                try:
                    return json.loads(text[:end + 1])
                except json.JSONDecodeError:
                    pass
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def normalize_label(label: str) -> str | None:
    label = label.strip().lower()
    if label in SENTIMENT_LABELS:
        return label
    mapping = {
        "pos": "positive", "neg": "negative", "neu": "neutral",
        "积极": "positive", "消极": "negative", "中性": "neutral",
        "正面": "positive", "负面": "negative",
    }
    return mapping.get(label)


def normalize_emotion(emotion: dict) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in EMOTION_KEYS:
        try:
            val = float(emotion.get(key, 0))
        except (ValueError, TypeError):
            val = 0.0
        result[key] = max(0.0, val)
    total = sum(result.values())
    if total > 0:
        for key in EMOTION_KEYS:
            result[key] = result[key] / total
    else:
        result["neutral"] = 1.0
    return result


def parse_single_prediction(raw: str, item_id: int) -> dict:
    result = {
        "id": item_id,
        "sentiment": {"label": "neutral", "point": 0.0},
        "emotion": {k: 0.0 for k in EMOTION_KEYS},
        "_raw": raw,
    }
    data = extract_json(raw)
    if data is None:
        result["_parse_error"] = "No valid JSON found"
        return result

    sentiment = data.get("sentiment", {})
    if isinstance(sentiment, dict):
        label = normalize_label(str(sentiment.get("label", "")))
        if label:
            result["sentiment"]["label"] = label
        try:
            result["sentiment"]["point"] = max(-1.0, min(1.0, float(sentiment.get("point", 0))))
        except (ValueError, TypeError):
            pass

    emotion = data.get("emotion", {})
    if isinstance(emotion, dict):
        result["emotion"] = normalize_emotion(emotion)

    return result


def parse_pair_prediction(raw: str, item_id: int) -> dict:
    result = {
        "id": item_id,
        "zh": {
            "sentiment": {"label": "neutral"},
            "emotion": {k: 0.0 for k in EMOTION_KEYS},
        },
        "en": {
            "sentiment": {"label": "neutral"},
            "emotion": {k: 0.0 for k in EMOTION_KEYS},
        },
        "cross_analysis": {},
        "_raw": raw,
    }
    data = extract_json(raw)
    if data is None:
        result["_parse_error"] = "No valid JSON found"
        return result

    for lang in ("zh", "en"):
        lang_data = data.get(lang, {})
        if isinstance(lang_data, dict):
            sentiment = lang_data.get("sentiment", {})
            if isinstance(sentiment, dict):
                label = normalize_label(str(sentiment.get("label", "")))
                if label:
                    result[lang]["sentiment"]["label"] = label
            emotion = lang_data.get("emotion", {})
            if isinstance(emotion, dict):
                result[lang]["emotion"] = normalize_emotion(emotion)

    cross = data.get("cross_analysis", {})
    if isinstance(cross, dict):
        result["cross_analysis"] = cross

    return result


# ─── Scoring functions ────────────────────────────────────────

def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    f1s = []
    for label in SENTIMENT_LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        f1s.append(f1)
    return float(np.mean(f1s))


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)


def vss(pred_em, true_em) -> float:
    sims = []
    for pe, te in zip(pred_em, true_em):
        pv = np.array([pe[k] for k in EMOTION_KEYS])
        tv = np.array([te[k] for k in EMOTION_KEYS])
        dot = np.dot(pv, tv)
        n1, n2 = np.linalg.norm(pv), np.linalg.norm(tv)
        sim = float(dot / (n1 * n2)) if n1 and n2 else 0.0
        sims.append((sim + 1.0) / 2.0)
    return float(np.mean(sims))


def lmr(pred_em, true_em) -> float:
    correct = 0
    for pe, te in zip(pred_em, true_em):
        pm = max(EMOTION_KEYS, key=lambda k: pe.get(k, 0))
        tm = max(EMOTION_KEYS, key=lambda k: te.get(k, 0))
        if pm == tm:
            correct += 1
    return correct / len(pred_em) if pred_em else 0.0


def js_divergence(p: list[float], q: list[float]) -> float:
    p_arr = np.clip(np.array(p), 1e-10, 1)
    q_arr = np.clip(np.array(q), 1e-10, 1)
    m = (p_arr + q_arr) / 2
    return float(0.5 * np.sum(p_arr * np.log(p_arr / m)) + 0.5 * np.sum(q_arr * np.log(q_arr / m)))


def edr(pred_em, true_em) -> float:
    sims = []
    for pe, te in zip(pred_em, true_em):
        pv = [pe[k] for k in EMOTION_KEYS]
        tv = [te[k] for k in EMOTION_KEYS]
        js = js_divergence(pv, tv)
        sims.append(1.0 / (1.0 + js))
    return float(np.mean(sims))


def emos(pred_em, true_em) -> float:
    return (vss(pred_em, true_em) + lmr(pred_em, true_em) + edr(pred_em, true_em)) / 3.0


def score_task1_or_2(y_true_label, y_pred_label, pred_em, true_em) -> dict:
    mf1 = macro_f1(y_true_label, y_pred_label)
    acc = accuracy(y_true_label, y_pred_label)
    e = emos(pred_em, true_em)
    return {
        "macro_f1": round(mf1, 4),
        "accuracy": round(acc, 4),
        "emos": round(e, 4),
        "vss": round(vss(pred_em, true_em), 4),
        "lmr": round(lmr(pred_em, true_em), 4),
        "edr": round(edr(pred_em, true_em), 4),
        "score": round(mf1 * 0.5 + e * 0.3 + acc * 0.2, 4),
    }


def label_consistency(zh_labels, en_labels) -> float:
    return sum(1 for z, e in zip(zh_labels, en_labels) if z == e) / len(zh_labels)


def correctness_anchor(zh_labels, en_labels, zh_true, en_true) -> float:
    count = 0
    for zl, el, zt, et in zip(zh_labels, en_labels, zh_true, en_true):
        if zl == el and (zl == zt or el == et):
            count += 1
    return count / len(zh_labels)


def score_task3(predictions, true_zh_labels, true_en_labels, true_zh_em, true_en_em) -> dict:
    zh_labels = [p["zh"]["sentiment"]["label"] for p in predictions]
    en_labels = [p["en"]["sentiment"]["label"] for p in predictions]
    zh_em = [p["zh"]["emotion"] for p in predictions]
    en_em = [p["en"]["emotion"] for p in predictions]
    lc = label_consistency(zh_labels, en_labels)
    ec = emos(zh_em, en_em)
    ca = correctness_anchor(zh_labels, en_labels, true_zh_labels, true_en_labels)
    return {
        "label_consistency": round(lc, 4),
        "emos_cross": round(ec, 4),
        "correctness_anchor": round(ca, 4),
        "score": round(lc * 0.4 + ec * 0.3 + ca * 0.3, 4),
    }


# ─── Task Runners ─────────────────────────────────────────────

def make_llm():
    return ChatOpenAI(
        model=MODEL_NAME,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )

def run_task1_single(llm, task_label, train_data, test_data, eval_data, cost_tracker,
                     zh_selector, en_selector, force=False):
    print(f"\n{'='*60}")
    print(f"Task1 [{task_label}]")
    print(f"  Train: {len(train_data)}  Test: {len(test_data)}")
    print(f"{'='*60}")

    completed_ids = set() if force else load_ids(f"task1_{task_label}")
    if completed_ids:
        print(f"  Resuming: {len(completed_ids)}/{len(test_data)} already done, skipping...")

    is_zh = task_label.startswith("zh") or task_label.endswith("zh") or task_label == "zh"
    selector = zh_selector if is_zh else en_selector
    errors = 0
    samples_since_refresh = 0
    llm_ref = [llm]
    first_new_sample = True

    for i, item in enumerate(test_data):
        if item["id"] in completed_ids:
            samples_since_refresh += 1
            if samples_since_refresh >= 25:
                del llm_ref[0]; gc.collect()
                llm_ref.append(make_llm())
                samples_since_refresh = 0
            continue

        if first_new_sample or samples_since_refresh >= 25:
            del llm_ref[0]; gc.collect()
            llm_ref.append(make_llm())
            samples_since_refresh = 0
            first_new_sample = False
        samples_since_refresh += 1

        source_book = item.get("source_book", "")
        text = item["text"]

        examples = selector.select(target_book=source_book)
        fewshot_text = format_fewshot_text(examples)
        ctx = build_sample_context(source_book, fewshot_text)
        reset_state()

        t0 = time.time()
        try:
            comprehension_result = ""
            if is_zh:
                comprehension_result = classical_comprehension_func(
                    llm_ref[0], text, ctx.book_context, ctx.genre_note)

            imagery_result = imagery_extraction_func(
                llm_ref[0], text, ctx.book_context, ctx.common_imageries, ctx.genre_note,
                comprehension_result)

            raw_answer = emotion_inference_func(
                llm_ref[0], text, ctx.book_context, ctx.genre_prior_note, ctx.fewshot_text,
                comprehension_result, imagery_result)

        except BaseException as e:
            print(f"  [{i+1}/{len(test_data)}] FATAL {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            elapsed = time.time() - t0
            pred = placeholder_pred(item["id"])
            append_pred(f"task1_{task_label}", pred)
            save_id(f"task1_{task_label}", item["id"])
            cost_tracker.start_sample()
            errors += 1
            continue

        elapsed = time.time() - t0
        pred = parse_single_prediction(raw_answer, item["id"])
        if pred.get("_parse_error"):
            errors += 1

        pred_label = pred["sentiment"]["label"]
        gt_label = item["sentiment"]["label"] if "sentiment" in item else "?"
        match = "OK" if pred_label == gt_label else "ERR"
        book_short = (source_book or "?")[:10]
        print(f"  [{i+1}/{len(test_data)}] {elapsed:.0f}s pred={pred_label:>8s} gt={gt_label:>8s} {match} "
              f"book={book_short}")

        append_pred(f"task1_{task_label}", pred)
        save_id(f"task1_{task_label}", item["id"])
        cost_tracker.start_sample()

    predictions = load_all_preds(f"task1_{task_label}")
    metrics = {}
    if eval_data is not None:
        eval_ids = {e["id"] for e in eval_data}
        eval_preds = [p for p in predictions if p["id"] in eval_ids and not p.get("_error")]
        if eval_preds:
            id_to_eval = {e["id"]: e for e in eval_data}
            y_true, y_pred, pred_em, true_em = [], [], [], []
            for p in eval_preds:
                e = id_to_eval.get(p["id"])
                if e:
                    y_true.append(e["sentiment"]["label"])
                    y_pred.append(p["sentiment"]["label"])
                    pred_em.append(p["emotion"])
                    true_em.append(e["emotion"])
            if y_true:
                metrics = score_task1_or_2(y_true, y_pred, pred_em, true_em)
                print(f"  Score={metrics['score']} MF1={metrics['macro_f1']} EMOS={metrics['emos']}")

    return predictions, metrics


def run_task1(llm, mode, zh_train, zh_test, en_train, en_test,
              eval_zh, eval_en, cost_tracker, force=False):
    zh_selector = StratifiedFewShot(zh_train)
    en_selector = StratifiedFewShot(en_train)
    results = {}

    zh_preds, zh_m = run_task1_single(llm, "zh", zh_train, zh_test, eval_zh,
                                       cost_tracker, zh_selector, en_selector, force)
    results["task1_zh"] = zh_m
    save_jsonl(zh_preds, os.path.join(OUTPUT_DIR, "task1_zh_pred.jsonl"))

    del llm; gc.collect()
    llm = make_llm()

    en_preds, en_m = run_task1_single(llm, "en", en_train, en_test, eval_en,
                                       cost_tracker, zh_selector, en_selector, force)
    results["task1_en"] = en_m
    save_jsonl(en_preds, os.path.join(OUTPUT_DIR, "task1_en_pred.jsonl"))

    return results


def run_task2(llm, mode, train_zh, train_en, zh_test, en_test,
              eval_zh, eval_en, cost_tracker, force=False):
    zh_selector = StratifiedFewShot(train_zh)
    en_selector = StratifiedFewShot(train_en)
    results = {}

    # ZH->EN
    label_zh2en = "task2_zh2en"
    print(f"\n{'='*60}\nTask2 [ZH→EN]\n{'='*60}")
    completed = set() if force else load_ids(label_zh2en)
    if completed:
        print(f"  Resuming: {len(completed)}/{len(en_test)} already done")

    samples_since_refresh = AGENT_REFRESH_INTERVAL  # force fresh agent
    holder = ContextHolder(SampleContext())

    for i, item in enumerate(en_test):
        if samples_since_refresh >= AGENT_REFRESH_INTERVAL:
            gc.collect()
            tools = _build_tools(llm, holder, is_pair=False, lang="en")
            agent = create_agent(model=llm, tools=tools, system_prompt=DEFAULT_SYSTEM_PROMPT_EN)
            samples_since_refresh = 0
        samples_since_refresh += 1
        if item["id"] in completed:
            continue
        source_book = item.get("source_book", "")
        text = item["text"]
        examples = zh_selector.select(target_book=source_book)
        fewshot_text = format_fewshot_text(examples)
        ctx = build_sample_context(source_book, fewshot_text)
        holder.update(ctx)
        reset_state()
        user_msg = build_user_message(holder, text, is_pair=False)
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}

        t0 = time.time()
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": user_msg}]}, config=config)
        except BaseException as e:
            print(f"  [{i+1}/{len(en_test)}] FATAL {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            pred = placeholder_pred(item["id"])
            append_pred(label_zh2en, pred)
            save_id(label_zh2en, item["id"])
            cost_tracker.start_sample()
            print(f"  [{i+1}/{len(en_test)}] ERR")
            continue

        elapsed = time.time() - t0
        raw = extract_final_answer(result)
        in_tok, out_tok = extract_token_usage(result)
        pred = parse_single_prediction(raw, item["id"])
        append_pred(label_zh2en, pred)
        save_id(label_zh2en, item["id"])
        report = cost_tracker.start_sample()
        report.total_duration_s = elapsed
        report.total_input_tokens = in_tok
        report.total_output_tokens = out_tok

        pred_label = pred["sentiment"]["label"]
        gt_label = item["sentiment"]["label"] if "sentiment" in item else "?"
        match = "OK" if pred_label == gt_label else "ERR"
        print(f"  [{i+1}/{len(en_test)}] {elapsed:.0f}s pred={pred_label:>8s} gt={gt_label:>8s} {match} "
              f"tok={in_tok}/{out_tok}")

    en_preds = load_all_preds(label_zh2en)
    if eval_en is not None:
        eval_ids = {e["id"] for e in eval_en}
        matched = [p for p in en_preds if p["id"] in eval_ids]
        y_true = [e["sentiment"]["label"] for e in eval_en if e["id"] in {p["id"] for p in matched}]
        y_pred = [p["sentiment"]["label"] for p in matched]
        pred_em = [p["emotion"] for p in matched]
        true_em = [e["emotion"] for e in eval_en if e["id"] in {p["id"] for p in matched}]
        if y_true:
            results["task2_zh2en"] = score_task1_or_2(y_true, y_pred, pred_em, true_em)
            print(f"  ZH->EN Score={results['task2_zh2en']['score']}")
    save_jsonl(en_preds, os.path.join(OUTPUT_DIR, "task2_zh2en_pred.jsonl"))

    del llm; gc.collect()
    llm = make_llm()

    # EN->ZH
    label_en2zh = "task2_en2zh"
    print(f"\n{'='*60}\nTask2 [EN→ZH]\n{'='*60}")
    completed = set() if force else load_ids(label_en2zh)
    if completed:
        print(f"  Resuming: {len(completed)}/{len(zh_test)} already done")

    samples_since_refresh = AGENT_REFRESH_INTERVAL  # force fresh
    holder = ContextHolder(SampleContext())

    for i, item in enumerate(zh_test):
        if samples_since_refresh >= AGENT_REFRESH_INTERVAL:
            gc.collect()
            tools = _build_tools(llm, holder, is_pair=False, lang="zh")
            agent = create_agent(model=llm, tools=tools, system_prompt=DEFAULT_SYSTEM_PROMPT)
            samples_since_refresh = 0
        samples_since_refresh += 1
        if item["id"] in completed:
            continue
        source_book = item.get("source_book", "")
        text = item["text"]
        examples = en_selector.select(target_book=source_book)
        fewshot_text = format_fewshot_text(examples)
        ctx = build_sample_context(source_book, fewshot_text)
        holder.update(ctx)
        reset_state()
        user_msg = build_user_message(holder, text, is_pair=False)
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}

        t0 = time.time()
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": user_msg}]}, config=config)
        except BaseException as e:
            print(f"  [{i+1}/{len(zh_test)}] FATAL {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            pred = placeholder_pred(item["id"])
            append_pred(label_en2zh, pred)
            save_id(label_en2zh, item["id"])
            cost_tracker.start_sample()
            print(f"  [{i+1}/{len(zh_test)}] ERR")
            continue

        elapsed = time.time() - t0
        raw = extract_final_answer(result)
        in_tok, out_tok = extract_token_usage(result)
        pred = parse_single_prediction(raw, item["id"])
        append_pred(label_en2zh, pred)
        save_id(label_en2zh, item["id"])
        report = cost_tracker.start_sample()
        report.total_duration_s = elapsed
        report.total_input_tokens = in_tok
        report.total_output_tokens = out_tok

        pred_label = pred["sentiment"]["label"]
        gt_label = item["sentiment"]["label"] if "sentiment" in item else "?"
        match = "OK" if pred_label == gt_label else "ERR"
        print(f"  [{i+1}/{len(zh_test)}] {elapsed:.0f}s pred={pred_label:>8s} gt={gt_label:>8s} {match} "
              f"tok={in_tok}/{out_tok}")

    zh_preds = load_all_preds(label_en2zh)
    if eval_zh is not None:
        eval_ids = {e["id"] for e in eval_zh}
        matched = [p for p in zh_preds if p["id"] in eval_ids]
        y_true = [e["sentiment"]["label"] for e in eval_zh if e["id"] in {p["id"] for p in matched}]
        y_pred = [p["sentiment"]["label"] for p in matched]
        pred_em = [p["emotion"] for p in matched]
        true_em = [e["emotion"] for e in eval_zh if e["id"] in {p["id"] for p in matched}]
        if y_true:
            results["task2_en2zh"] = score_task1_or_2(y_true, y_pred, pred_em, true_em)
            print(f"  EN->ZH Score={results['task2_en2zh']['score']}")
    save_jsonl(zh_preds, os.path.join(OUTPUT_DIR, "task2_en2zh_pred.jsonl"))

    return results


def run_task3_dev(llm, zh_train, en_train, labeled_pairs, cost_tracker, force=False):
    label = "task3_dev"
    completed = set() if force else load_ids(label)
    if completed:
        print(f"  Resuming: {len(completed)}/{len(labeled_pairs)} already done")

    zh_selector = StratifiedFewShot(zh_train)
    en_selector = StratifiedFewShot(en_train)

    print(f"\n{'='*60}")
    print(f"Task3 [dev labeled: {len(labeled_pairs)} pairs]")
    print(f"{'='*60}")

    holder = ContextHolder(SampleContext())
    tools = _build_tools(llm, holder, is_pair=True)
    agent = create_agent(model=llm, tools=tools, system_prompt=DEFAULT_SYSTEM_PROMPT)

    for i, pair in enumerate(labeled_pairs):
        if pair["id"] in completed:
            continue
        source_book = pair.get("source_book", "")
        zh_text = pair["zh"]["text"]
        en_text = pair["en"]["text"]

        zh_examples = zh_selector.select(target_book=source_book)
        en_examples = en_selector.select(target_book=source_book)
        fewshot_text = format_pair_fewshot_text(zh_examples, en_examples)
        ctx = build_sample_context(source_book, fewshot_text)
        holder.update(ctx)
        reset_state()

        probe_needed, signals = prefilter_pair(zh_text, en_text, source_book)
        extra = ""
        if probe_needed:
            extra = (
                f"\n\n【注意】启发式检测提示可能存在跨语言情感差异"
                f"（信号: {', '.join(signals)}），请调用 divergence_probe 进行判断。"
            )
        user_msg = build_user_message(holder, "", is_pair=True,
                                       zh_text=zh_text, en_text=en_text) + extra
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}

        t0 = time.time()
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": user_msg}]}, config=config)
        except BaseException as e:
            print(f"  [{i+1}/{len(labeled_pairs)}] FATAL {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            pred = {
                "id": pair["id"],
                "zh": {"sentiment": {"label": "neutral"}, "emotion": {k: 0.0 for k in EMOTION_KEYS}},
                "en": {"sentiment": {"label": "neutral"}, "emotion": {k: 0.0 for k in EMOTION_KEYS}},
                "cross_analysis": {}, "_error": str(e),
            }
            append_pred(label, pred)
            save_id(label, pair["id"])
            cost_tracker.start_sample()
            print(f"  [{i+1}/{len(labeled_pairs)}] ERR")
            continue

        elapsed = time.time() - t0
        raw_answer = extract_final_answer(result)
        in_tok, out_tok = extract_token_usage(result)
        pred = parse_pair_prediction(raw_answer, pair["id"])
        append_pred(label, pred)
        save_id(label, pair["id"])
        report = cost_tracker.start_sample()
        report.total_duration_s = elapsed
        report.total_input_tokens = in_tok
        report.total_output_tokens = out_tok

        zh_pred_label = pred["zh"]["sentiment"]["label"]
        en_pred_label = pred["en"]["sentiment"]["label"]
        zh_gt = pair["zh"]["sentiment"]["label"]
        en_gt = pair["en"]["sentiment"]["label"]
        zh_match = "OK" if zh_pred_label == zh_gt else "ERR"
        en_match = "OK" if en_pred_label == en_gt else "ERR"
        con = "Y" if zh_pred_label == en_pred_label else "N"
        print(f"  [{i+1}/{len(labeled_pairs)}] {elapsed:.0f}s "
              f"zh={zh_pred_label:>8s}({zh_match}) en={en_pred_label:>8s}({en_match}) "
              f"cons={con} tok={in_tok}/{out_tok}")

    predictions = load_all_preds(label)
    zh_true_labels = [pair["zh"]["sentiment"]["label"] for pair in labeled_pairs]
    en_true_labels = [pair["en"]["sentiment"]["label"] for pair in labeled_pairs]
    zh_true_em = [pair["zh"]["emotion"] for pair in labeled_pairs]
    en_true_em = [pair["en"]["emotion"] for pair in labeled_pairs]
    metrics = score_task3(predictions, zh_true_labels, en_true_labels, zh_true_em, en_true_em)
    print(f"  LC={metrics['label_consistency']} EC={metrics['emos_cross']} CA={metrics['correctness_anchor']} Score={metrics['score']}")

    return predictions, metrics


def run_task3_test(llm, zh_train, en_train, cost_tracker, force=False):
    pairs = load_jsonl(os.path.join(TASK3_DIR, "test_pairs_public.jsonl"))
    label = "task3"
    completed = set() if force else load_ids(label)
    if completed:
        print(f"  Resuming: {len(completed)}/{len(pairs)} already done")

    zh_selector = StratifiedFewShot(zh_train)
    en_selector = StratifiedFewShot(en_train)

    print(f"\n{'='*60}")
    print(f"Task3 [test: {len(pairs)} pairs, no labels]")
    print(f"{'='*60}")

    holder = ContextHolder(SampleContext())
    tools = _build_tools(llm, holder, is_pair=True)
    agent = create_agent(model=llm, tools=tools, system_prompt=DEFAULT_SYSTEM_PROMPT)

    for i, item in enumerate(pairs):
        if item["id"] in completed:
            continue
        source_book = item.get("source_book", "")
        zh_text = item["zh"]["text"]
        en_text = item["en"]["text"]

        zh_examples = zh_selector.select(target_book=source_book)
        en_examples = en_selector.select(target_book=source_book)
        fewshot_text = format_pair_fewshot_text(zh_examples, en_examples)
        ctx = build_sample_context(source_book, fewshot_text)
        holder.update(ctx)
        reset_state()

        probe_needed, signals = prefilter_pair(zh_text, en_text, source_book)
        extra = ""
        if probe_needed:
            extra = (
                f"\n\n【注意】启发式检测提示可能存在跨语言情感差异"
                f"（信号: {', '.join(signals)}），请调用 divergence_probe 进行判断。"
            )
        user_msg = build_user_message(holder, "", is_pair=True,
                                       zh_text=zh_text, en_text=en_text) + extra
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}

        t0 = time.time()
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": user_msg}]}, config=config)
        except BaseException as e:
            print(f"  [{i+1}/{len(pairs)}] FATAL {type(e).__name__}: {e}")
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            pred = {
                "id": item["id"],
                "zh": {"sentiment": {"label": "neutral"}, "emotion": {k: 0.0 for k in EMOTION_KEYS}},
                "en": {"sentiment": {"label": "neutral"}, "emotion": {k: 0.0 for k in EMOTION_KEYS}},
                "cross_analysis": {}, "_error": str(e),
            }
            append_pred(label, pred)
            save_id(label, item["id"])
            cost_tracker.start_sample()
            print(f"  [{i+1}/{len(pairs)}] ERR")
            continue

        elapsed = time.time() - t0
        raw_answer = extract_final_answer(result)
        in_tok, out_tok = extract_token_usage(result)
        pred = parse_pair_prediction(raw_answer, item["id"])
        append_pred(label, pred)
        save_id(label, item["id"])
        report = cost_tracker.start_sample()
        report.total_duration_s = elapsed
        report.total_input_tokens = in_tok
        report.total_output_tokens = out_tok

        zh_pred_label = pred["zh"]["sentiment"]["label"]
        en_pred_label = pred["en"]["sentiment"]["label"]
        con = "Y" if zh_pred_label == en_pred_label else "N"
        print(f"  [{i+1}/{len(pairs)}] {elapsed:.0f}s "
              f"zh={zh_pred_label:>8s} en={en_pred_label:>8s} "
              f"cons={con} tok={in_tok}/{out_tok}")

    predictions = load_all_preds(label)
    path = os.path.join(OUTPUT_DIR, "task3_pred.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for pred in predictions:
            line = {"id": pred["id"], "zh": pred["zh"], "en": pred["en"]}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"  Submitted to {path}")

    return predictions, {"score": "see leaderboard"}


# ─── Helpers ──────────────────────────────────────────────────

def placeholder_pred(item_id: int) -> dict:
    return {
        "id": item_id,
        "sentiment": {"label": "neutral", "point": 0.0},
        "emotion": {k: 0.0 for k in EMOTION_KEYS},
        "_error": "agent_fatal",
    }


def _get_tool_names(result: dict) -> list[str]:
    names = []
    for msg in result.get("messages", []):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                if isinstance(tc, dict) and "name" in tc:
                    names.append(tc["name"])
    return names


# ─── Main ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Agentic Track-A Pipeline (LangChain)")
    parser.add_argument("--mode", choices=["dev", "test"], default="dev")
    parser.add_argument("--task", choices=["task1", "task2", "task3", "all"], default="task1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--force", action="store_true",
                        help="Ignore checkpoints and re-run all samples")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    task = args.task

    llm = make_llm()
    if args.model:
        llm.model = args.model

    cost_tracker = CostTracker()
    results: dict[str, dict] = {}

    if args.force:
        print("  --force: clearing all checkpoints...")
        for label in ["task1_zh", "task1_en", "task2_zh2en", "task2_en2zh", "task3_dev", "task3"]:
            reset_checkpoint(label)

    if task in ("task1", "all"):
        zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
        en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))
        if args.mode == "dev":
            zh_test = load_jsonl(os.path.join(TASK1_DIR, "zh_dev.jsonl"))
            en_test = load_jsonl(os.path.join(TASK1_DIR, "en_dev.jsonl"))
            eval_zh, eval_en = zh_test, en_test
        else:
            zh_test = load_jsonl(os.path.join(TASK1_DIR, "zh_test_public.jsonl"))
            en_test = load_jsonl(os.path.join(TASK1_DIR, "en_test_public.jsonl"))
            eval_zh, eval_en = None, None
        results.update(run_task1(llm, args.mode, zh_train, zh_test, en_train, en_test,
                                  eval_zh, eval_en, cost_tracker, force=args.force))
        del llm; gc.collect()
        llm = make_llm()

    if task in ("task2", "all"):
        train_zh = load_jsonl(os.path.join(TASK2_DIR, "train_zh.jsonl"))
        train_en = load_jsonl(os.path.join(TASK2_DIR, "train_en.jsonl"))
        if args.mode == "dev":
            zh_test = load_jsonl(os.path.join(TASK2_DIR, "dev_zh.jsonl"))
            en_test = load_jsonl(os.path.join(TASK2_DIR, "dev_en.jsonl"))
            eval_zh, eval_en = zh_test, en_test
        else:
            zh_test = load_jsonl(os.path.join(TASK2_DIR, "test_zh_public.jsonl"))
            en_test = load_jsonl(os.path.join(TASK2_DIR, "test_en_public.jsonl"))
            eval_zh, eval_en = None, None
        results.update(run_task2(llm, args.mode, train_zh, train_en, zh_test, en_test,
                                  eval_zh, eval_en, cost_tracker, force=args.force))

    if task in ("task3", "all"):
        zh_train = load_jsonl(os.path.join(TASK1_DIR, "zh_train.jsonl"))
        en_train = load_jsonl(os.path.join(TASK1_DIR, "en_train.jsonl"))
        if args.mode == "dev":
            from context.stratified_fewshot import StratifiedFewShot
            zh_data = load_jsonl(os.path.join(TASK1_DIR, "zh_dev.jsonl"))
            en_data = load_jsonl(os.path.join(TASK1_DIR, "en_dev.jsonl"))
            en_map = {d["id"]: d for d in en_data}
            labeled_pairs = []
            for zh_item in zh_data:
                en_item = en_map.get(zh_item["id"])
                if en_item:
                    labeled_pairs.append({
                        "id": zh_item["id"],
                        "source_book": zh_item.get("source_book", ""),
                        "zh": {"text": zh_item["text"], "sentiment": zh_item["sentiment"], "emotion": zh_item["emotion"]},
                        "en": {"text": en_item["text"], "sentiment": en_item["sentiment"], "emotion": en_item["emotion"]},
                    })
            _, t3_m = run_task3_dev(llm, zh_train, en_train, labeled_pairs, cost_tracker, force=args.force)
        else:
            _, t3_m = run_task3_test(llm, zh_train, en_train, cost_tracker, force=args.force)
        results["task3"] = t3_m

    cost_summary = cost_tracker.summary()
    cost_estimate = cost_tracker.estimate_cost(cost_summary)

    results_json = {
        "timestamp": datetime.datetime.now().isoformat(),
        "mode": args.mode,
        "model": llm.model,
        "architecture": "LangChain-Agentic",
        "tasks": results,
    }
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results_json, f, ensure_ascii=False, indent=2)

    cost_json = {
        "timestamp": datetime.datetime.now().isoformat(),
        "mode": args.mode,
        "task": task,
        "usage": cost_summary,
        "cost_estimate": cost_estimate,
    }
    with open(os.path.join(OUTPUT_DIR, "cost_report.json"), "w", encoding="utf-8") as f:
        json.dump(cost_json, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print("Results:")
    for k, v in results.items():
        if isinstance(v, dict) and "score" in v:
            print(f"  {k}: Score={v['score']}")
        else:
            print(f"  {k}: {v}")
    print(f"\nTotal tokens: in={cost_summary['total_input_tokens']} out={cost_summary['total_output_tokens']}")
    print(f"Est. cost: ${cost_estimate.get('estimated_cost_usd', 'N/A')}")
    print(f"\nOutput: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
