import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from .config import ID2SENTIMENT, TrainConfig, resolve_model_name
from .dataset import CachedPairDataset, CachedSentimentDataset, collate_batch, load_jsonl
from .inference import decode_emotion_probs, decode_sentiment_labels
from .metrics import (
    predictions_to_submission_row,
    predictions_to_task3_row,
    write_jsonl,
)
from .model import DualHeadXLMRoberta
from .utils import get_device, load_checkpoint, load_inference_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict and generate BCCL-CSA submissions")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to checkpoint dir (contains best/)")
    parser.add_argument("--task", choices=["task1_zh", "task1_en", "task2_zh2en", "task2_en2zh", "task3"], required=True)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--output_file", type=Path, required=True)
    parser.add_argument("--model_name", default="xlm-roberta-large")
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--neutral_penalty", type=float, default=None)
    parser.add_argument("--emotion_temperature", type=float, default=None)
    return parser.parse_args()


def resolve_test_path(task: str, data_root: Path) -> Path:
    task1 = data_root / "task1"
    task2 = data_root / "task2"
    task3 = data_root / "task3"
    mapping = {
        "task1_zh": task1 / "zh_test_public.jsonl",
        "task1_en": task1 / "en_test_public.jsonl",
        "task2_zh2en": task2 / "test_en_public.jsonl",
        "task2_en2zh": task2 / "test_zh_public.jsonl",
        "task3": task3 / "test_pairs_public.jsonl",
    }
    return mapping[task]


@torch.no_grad()
def predict_single_texts(model, dataloader, device, inference_config: dict) -> list[dict]:
    model.eval()
    rows = []
    neutral_penalty = inference_config["neutral_penalty"]
    emotion_temperature = inference_config["emotion_temperature"]

    for batch in tqdm(dataloader, desc="Predict"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        sentiment_logits = outputs["sentiment_logits"].cpu().numpy()
        emotion_logits = outputs["emotion_logits"].cpu().numpy()
        pred_labels, pred_ids = decode_sentiment_labels(sentiment_logits, neutral_penalty=neutral_penalty)
        emotion_preds = decode_emotion_probs(emotion_logits, temperature=emotion_temperature)

        for sample_id, label, _, emotion in zip(batch["id"], pred_labels, pred_ids, emotion_preds):
            rows.append(
                predictions_to_submission_row(
                    sample_id=int(sample_id),
                    sentiment_label=label,
                    emotion_probs=emotion,
                )
            )
    rows.sort(key=lambda x: x["id"])
    return rows


@torch.no_grad()
def predict_pairs(model, dataloader, device, inference_config: dict) -> list[dict]:
    model.eval()
    rows = []
    neutral_penalty = inference_config["neutral_penalty"]
    emotion_temperature = inference_config["emotion_temperature"]

    for batch in tqdm(dataloader, desc="Predict pairs"):
        zh_outputs = model(
            input_ids=batch["zh_input_ids"].to(device),
            attention_mask=batch["zh_attention_mask"].to(device),
        )
        en_outputs = model(
            input_ids=batch["en_input_ids"].to(device),
            attention_mask=batch["en_attention_mask"].to(device),
        )

        zh_labels, zh_ids = decode_sentiment_labels(
            zh_outputs["sentiment_logits"].cpu().numpy(),
            neutral_penalty=neutral_penalty,
        )
        en_labels, en_ids = decode_sentiment_labels(
            en_outputs["sentiment_logits"].cpu().numpy(),
            neutral_penalty=neutral_penalty,
        )
        zh_emotions = decode_emotion_probs(
            zh_outputs["emotion_logits"].cpu().numpy(),
            temperature=emotion_temperature,
        )
        en_emotions = decode_emotion_probs(
            en_outputs["emotion_logits"].cpu().numpy(),
            temperature=emotion_temperature,
        )

        for sample_id, zl, el, ze, ee in zip(batch["id"], zh_labels, en_labels, zh_emotions, en_emotions):
            rows.append(
                predictions_to_task3_row(
                    sample_id=int(sample_id),
                    label_zh=zl,
                    emotion_zh=ze,
                    label_en=el,
                    emotion_en=ee,
                )
            )
    rows.sort(key=lambda x: x["id"])
    return rows


def main() -> None:
    args = parse_args()
    cfg = TrainConfig()
    data_root = args.data_root or cfg.data_root
    device = get_device()
    max_length = args.max_length if args.max_length is not None else cfg.max_length

    ckpt_dir = args.checkpoint / "best" if (args.checkpoint / "best").exists() else args.checkpoint
    inference_config = load_inference_config(ckpt_dir)
    if args.neutral_penalty is not None:
        inference_config["neutral_penalty"] = args.neutral_penalty
    if args.emotion_temperature is not None:
        inference_config["emotion_temperature"] = args.emotion_temperature

    model_name = resolve_model_name(args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = DualHeadXLMRoberta(model_name=model_name).to(device)
    load_checkpoint(model, ckpt_dir, device)

    test_path = resolve_test_path(args.task, data_root)
    records = load_jsonl(test_path)

    loader_kwargs = {"num_workers": cfg.num_workers, "pin_memory": device.type == "cuda"}
    if cfg.num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    if args.task == "task3":
        dataset = CachedPairDataset(records, tokenizer, max_length)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_batch,
            **loader_kwargs,
        )
        rows = predict_pairs(model, dataloader, device, inference_config)
    else:
        dataset = CachedSentimentDataset(records, tokenizer, max_length)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_batch,
            **loader_kwargs,
        )
        rows = predict_single_texts(model, dataloader, device, inference_config)

    write_jsonl(args.output_file, rows)
    print(
        json.dumps(
            {
                "task": args.task,
                "num_samples": len(rows),
                "output": str(args.output_file),
                **inference_config,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
