import json
import re
import os
from typing import Any

from config import EMOTION_KEYS, OUTPUT_DIR, SENTIMENT_LABELS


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
        for end in [len(text)] + [i for i, c in enumerate(text) if c == "}"]:
            end = max(end, 0)
            try:
                return json.loads(text[:end + 1])
            except json.JSONDecodeError:
                pass
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    return None


def normalize_sentiment_label(label: str) -> str | None:
    label = label.strip().lower()
    if label in SENTIMENT_LABELS:
        return label
    mapping = {
        "pos": "positive", "neg": "negative", "neu": "neutral",
        "积极": "positive", "消极": "negative", "中性": "neutral",
        "正面": "positive", "负面": "negative",
    }
    return mapping.get(label)


def validate_sentiment_point(point: Any) -> float:
    try:
        p = float(point)
    except (ValueError, TypeError):
        return 0.0
    return max(-1.0, min(1.0, p))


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


def parse_single_prediction(raw_output: str, item_id: int) -> dict:
    result = {
        "id": item_id,
        "sentiment": {"label": "neutral", "point": 0.0},
        "emotion": {k: 0.0 for k in EMOTION_KEYS},
        "_raw": raw_output,
    }
    data = extract_json(raw_output)
    if data is None:
        result["_parse_error"] = "No valid JSON found"
        return result

    sentiment = data.get("sentiment", {})
    if isinstance(sentiment, dict):
        label = normalize_sentiment_label(str(sentiment.get("label", "")))
        if label:
            result["sentiment"]["label"] = label
        result["sentiment"]["point"] = validate_sentiment_point(
            sentiment.get("point", 0.0)
        )

    emotion = data.get("emotion", {})
    if isinstance(emotion, dict):
        result["emotion"] = normalize_emotion(emotion)

    return result


def parse_pair_prediction(raw_output: str, item_id: int) -> dict:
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
        "_raw": raw_output,
    }
    data = extract_json(raw_output)
    if data is None:
        result["_parse_error"] = "No valid JSON found"
        return result

    for lang in ("zh", "en"):
        lang_data = data.get(lang, {})
        if isinstance(lang_data, dict):
            sentiment = lang_data.get("sentiment", {})
            if isinstance(sentiment, dict):
                label = normalize_sentiment_label(str(sentiment.get("label", "")))
                if label:
                    result[lang]["sentiment"]["label"] = label
            emotion = lang_data.get("emotion", {})
            if isinstance(emotion, dict):
                result[lang]["emotion"] = normalize_emotion(emotion)

    return result


def generate_task1_submission(predictions: list[dict], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for pred in predictions:
            line = {
                "id": pred["id"],
                "sentiment": pred["sentiment"],
                "emotion": pred["emotion"],
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def generate_task2_submission(predictions: list[dict], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for pred in predictions:
            line = {
                "id": pred["id"],
                "sentiment": pred["sentiment"],
                "emotion": pred["emotion"],
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def generate_task3_submission(predictions: list[dict], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for pred in predictions:
            line = {
                "id": pred["id"],
                "zh": pred["zh"],
                "en": pred["en"],
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
