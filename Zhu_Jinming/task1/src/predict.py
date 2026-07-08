"""Generate Task1 submission predictions for zh/en test sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import OUTPUT_DIR, TrainConfig
from .data import SentimentDataset, read_jsonl
from .metrics import logits_to_prediction
from .model import MultiTaskSentimentModel
from .train import collate_batch


def load_model(checkpoint_dir: Path, device: torch.device):
    with open(checkpoint_dir / "train_config.json", encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = MultiTaskSentimentModel(
        meta.get("model_path", meta["model_name"]),
        pooling=meta.get("pooling", "mean"),
    )
    model.load_state_dict(torch.load(checkpoint_dir / "model.pt", map_location=device))
    model.to(device)
    model.eval()
    return model, tokenizer, meta


@torch.no_grad()
def predict_file(
    lang: str,
    checkpoint_dir: Path,
    output_path: Path,
    batch_size: int = 16,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, meta = load_model(checkpoint_dir, device)

    config = TrainConfig(lang=lang)
    records = read_jsonl(config.test_file())
    dataset = SentimentDataset(
        records,
        tokenizer,
        meta.get("max_length", config.max_length),
        has_labels=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    predictions = []
    sentiment_bias = meta.get("sentiment_bias")
    for batch in loader:
        outputs = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
        )
        logits = outputs["sentiment_logits"].cpu().numpy()
        points = outputs["sentiment_point"].cpu().numpy()
        emotions = outputs["emotion_probs"].cpu().numpy()

        for idx, sample_id in enumerate(batch["id"]):
            pred = logits_to_prediction(
                logits[idx], points[idx], emotions[idx], sentiment_bias=sentiment_bias
            )
            predictions.append({"id": sample_id, **pred})

    id_order = {item["id"]: i for i, item in enumerate(records)}
    predictions.sort(key=lambda x: id_order[x["id"]])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in predictions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(predictions)} predictions to {output_path}")


def merge_zh_en_predictions(zh_path: Path, en_path: Path, output_path: Path) -> None:
    """Merge zh/en predictions into official task1_pred.jsonl (zh rows + en rows)."""
    lines = []
    for path in [zh_path, en_path]:
        with open(path, encoding="utf-8") as f:
            lines.extend(line.strip() for line in f if line.strip())
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Merged submission saved to {output_path} ({len(lines)} lines)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["zh", "en", "both"], default="both")
    parser.add_argument("--output_dir", type=str, default=str(OUTPUT_DIR / "predictions"))
    parser.add_argument("--zh_checkpoint", type=str, default=None)
    parser.add_argument("--en_checkpoint", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    langs = ["zh", "en"] if args.lang == "both" else [args.lang]
    paths = {}

    for lang in langs:
        checkpoint = (
            Path(args.zh_checkpoint if lang == "zh" else args.en_checkpoint)
            if (args.zh_checkpoint if lang == "zh" else args.en_checkpoint)
            else TrainConfig(lang=lang).checkpoint_dir()
        )
        out_path = out_dir / f"{lang}_test_pred.jsonl"
        predict_file(lang, checkpoint, out_path)
        paths[lang] = out_path

    if args.lang == "both":
        merge_zh_en_predictions(
            paths["zh"],
            paths["en"],
            out_dir / "task1_pred.jsonl",
        )


if __name__ == "__main__":
    main()
