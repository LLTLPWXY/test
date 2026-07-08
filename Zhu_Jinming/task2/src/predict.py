"""Generate Task2 zero-shot submission predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import OUTPUT_DIR, Task2Config
from .task1_bridge import load

_t1 = load()
MultiTaskSentimentModel = _t1["MultiTaskSentimentModel"]
SentimentDataset = _t1["SentimentDataset"]
logits_to_prediction = _t1["logits_to_prediction"]
read_jsonl = _t1["read_jsonl"]
collate_batch = _t1["collate_batch"]


def load_model(checkpoint_dir: Path, device: torch.device):
    with open(checkpoint_dir / "train_config.json", encoding="utf-8") as f:
        meta = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = MultiTaskSentimentModel(
        meta.get("model_path", meta["model_name"]),
        pooling=meta.get("pooling", "mean"),
    )
    model.load_state_dict(
        torch.load(checkpoint_dir / "model.pt", map_location=device)
    )
    model.to(device)
    model.eval()
    return model, tokenizer, meta


@torch.no_grad()
def predict_direction(
    config: Task2Config,
    checkpoint_dir: Path | None = None,
    output_path: Path | None = None,
    batch_size: int = 16,
) -> Path:
    """Predict target-language test set for one transfer direction."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = checkpoint_dir or config.checkpoint_dir()
    if not (ckpt / "model.pt").exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}\n"
            f"请先训练: cd task2 && python train.py --direction {config.direction}"
        )
    model, tokenizer, meta = load_model(ckpt, device)

    test_max_length = meta.get("test_max_length", config.test_max_length())
    records = read_jsonl(config.test_file())
    dataset = SentimentDataset(
        records, tokenizer, test_max_length, has_labels=False
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
    )

    sentiment_bias = meta.get("sentiment_bias")
    predictions = []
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
                logits[idx],
                points[idx],
                emotions[idx],
                sentiment_bias=sentiment_bias,
            )
            predictions.append({"id": sample_id, **pred})

    id_order = {item["id"]: i for i, item in enumerate(records)}
    predictions.sort(key=lambda x: id_order[x["id"]])

    if output_path is None:
        output_path = (
            config.output_dir / "predictions" / f"task2_{config.direction}_pred.jsonl"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in predictions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"[{config.direction}] Saved {len(predictions)} predictions to {output_path}"
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--direction",
        choices=["zh2en", "en2zh", "both"],
        default="both",
    )
    parser.add_argument(
        "--output_dir", type=str, default=str(OUTPUT_DIR / "predictions")
    )
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    directions = ["zh2en", "en2zh"] if args.direction == "both" else [args.direction]
    for direction in directions:
        config = Task2Config.for_direction(direction)
        ckpt = Path(args.checkpoint_dir) if args.checkpoint_dir else None
        predict_direction(
            config,
            checkpoint_dir=ckpt,
            output_path=Path(args.output_dir) / f"task2_{direction}_pred.jsonl",
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
