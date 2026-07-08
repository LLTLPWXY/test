"""Generate Task3 submission from pair consistency model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import Task3Config
from .data import TestPairDataset, collate_pairs, read_test_pairs
from .model import PairConsistencyModel
from .task1_bridge import load

_t1 = load()
emotion_vector_to_dict = _t1["emotion_vector_to_dict"]
ID2SENTIMENT = _t1["ID2SENTIMENT"]
EMOTION_KEYS = _t1["EMOTION_KEYS"]


def load_pair_model(checkpoint_dir: Path, device: torch.device):
    with open(checkpoint_dir / "train_config.json", encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=False)
    model = PairConsistencyModel(
        meta.get("model_path", meta["model_name"]),
        zh_pooling="mean",
        en_pooling="mixed",
    )
    model.load_state_dict(
        torch.load(checkpoint_dir / "model.pt", map_location=device)
    )
    model.to(device)
    model.eval()
    fuse = meta.get("fuse_predictions", True)
    return model, tokenizer, meta, fuse


def format_side(label_id: int, emotion_vec: np.ndarray) -> dict:
    return {
        "sentiment": {"label": ID2SENTIMENT[int(label_id)]},
        "emotion": emotion_vector_to_dict(emotion_vec),
    }


@torch.no_grad()
def predict_from_task1(config: Task3Config) -> list[dict]:
    """Fallback: Task1 zh/en models on parallel test pairs (no Task3 checkpoint)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MultiTaskSentimentModel = _t1["MultiTaskSentimentModel"]
    records = read_test_pairs(config.test_pairs_file())

    def run_side(lang: str, texts: list[str], max_length: int, pooling: str):
        ckpt = (
            config.task1_zh_checkpoint()
            if lang == "zh"
            else config.task1_en_checkpoint()
        )
        if not (ckpt / "model.pt").exists():
            raise FileNotFoundError(f"Task1 checkpoint missing: {ckpt}")
        with open(ckpt / "train_config.json", encoding="utf-8") as f:
            meta = json.load(f)
        tokenizer = AutoTokenizer.from_pretrained(ckpt, use_fast=False)
        model = MultiTaskSentimentModel(
            meta.get("model_path", meta["model_name"]),
            pooling=meta.get("pooling", pooling),
        )
        model.load_state_dict(
            torch.load(ckpt / "model.pt", map_location=device)
        )
        model.to(device)
        model.eval()
        bias = meta.get("sentiment_bias")
        logits_list, emo_list = [], []
        for i in range(0, len(texts), config.eval_batch_size):
            chunk = texts[i : i + config.eval_batch_size]
            enc = tokenizer(
                chunk,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            out = model(enc["input_ids"].to(device), enc["attention_mask"].to(device))
            logits = out["sentiment_logits"].cpu().numpy()
            if bias:
                logits = logits + np.asarray(bias, dtype=float)
            logits_list.append(logits)
            emo_list.append(out["emotion_probs"].cpu().numpy())
        return np.concatenate(logits_list), np.concatenate(emo_list)

    zh_texts = [r["zh"]["text"] for r in records]
    en_texts = [r["en"]["text"] for r in records]
    zh_logits, zh_emo = run_side("zh", zh_texts, config.zh_max_length(), "mean")
    en_logits, en_emo = run_side("en", en_texts, config.en_max_length(), "mixed")

    predictions = []
    for i, rec in enumerate(records):
        predictions.append(
            {
                "id": rec["id"],
                "zh": format_side(int(zh_logits[i].argmax()), zh_emo[i]),
                "en": format_side(int(en_logits[i].argmax()), en_emo[i]),
            }
        )
    return predictions


@torch.no_grad()
def predict_test_pairs(
    config: Task3Config,
    checkpoint_dir: Path | None = None,
    allow_task1_fallback: bool = False,
) -> list[dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = checkpoint_dir or config.checkpoint_dir()
    if not (ckpt / "model.pt").exists():
        if allow_task1_fallback:
            print("[WARN] Task3 checkpoint missing; using Task1 zh/en models.")
            return predict_from_task1(config)
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}\n请先运行: python run_all.py"
        )

    model, tokenizer, meta, fuse = load_pair_model(ckpt, device)
    zh_len = meta.get("zh_max_length", config.zh_max_length())
    en_len = meta.get("en_max_length", config.en_max_length())

    records = read_test_pairs(config.test_pairs_file())
    dataset = TestPairDataset(records, tokenizer, tokenizer, zh_len, en_len)
    loader = DataLoader(
        dataset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        collate_fn=collate_pairs,
    )

    predictions = []
    for batch in loader:
        zh_out, en_out = model(
            batch["zh_input_ids"].to(device),
            batch["zh_attention_mask"].to(device),
            batch["en_input_ids"].to(device),
            batch["en_attention_mask"].to(device),
        )
        zh_logits = zh_out["sentiment_logits"].cpu().numpy()
        en_logits = en_out["sentiment_logits"].cpu().numpy()
        zh_emo = zh_out["emotion_probs"].cpu().numpy()
        en_emo = en_out["emotion_probs"].cpu().numpy()

        if fuse:
            fused_logits = zh_logits + en_logits
            label_ids = fused_logits.argmax(axis=1)
            fused_emo = (zh_emo + en_emo) / 2.0
            fused_emo = fused_emo / fused_emo.sum(axis=1, keepdims=True).clip(min=1e-8)
            for i, sample_id in enumerate(batch["id"]):
                sid = int(label_ids[i])
                vec = fused_emo[i]
                side = format_side(sid, vec)
                predictions.append({"id": sample_id, "zh": side, "en": side})
        else:
            for i, sample_id in enumerate(batch["id"]):
                predictions.append(
                    {
                        "id": sample_id,
                        "zh": format_side(zh_logits[i].argmax(), zh_emo[i]),
                        "en": format_side(en_logits[i].argmax(), en_emo[i]),
                    }
                )

    id_order = {r["id"]: i for i, r in enumerate(records)}
    predictions.sort(key=lambda x: id_order[x["id"]])
    return predictions


def save_predictions(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} pairs to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    args = parser.parse_args()

    config = Task3Config()
    ckpt = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    preds = predict_test_pairs(config, ckpt)
    out = (
        Path(args.output)
        if args.output
        else config.output_dir / "predictions" / "task3_pred.jsonl"
    )
    save_predictions(preds, out)


if __name__ == "__main__":
    main()
