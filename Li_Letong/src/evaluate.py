import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ID2SENTIMENT, TrainConfig, resolve_model_name
from .dataset import CachedPairDataset, CachedSentimentDataset, collate_batch, load_jsonl
from .metrics import evaluate_task12, evaluate_task3, normalize_emotion_probs
from .model import DualHeadXLMRoberta
from .utils import get_device, load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate BCCL-CSA model on dev set")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=["task1_zh", "task1_en", "task2_zh2en", "task2_en2zh", "task3"], required=True)
    parser.add_argument("--data_root", type=Path, default=None)
    parser.add_argument("--model_name", default="xlm-roberta-large")
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    cfg = TrainConfig()
    data_root = args.data_root or cfg.data_root
    device = get_device()

    ckpt_dir = args.checkpoint / "best" if (args.checkpoint / "best").exists() else args.checkpoint
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(ckpt_dir)
    model = DualHeadXLMRoberta(model_name=resolve_model_name(args.model_name)).to(device)
    load_checkpoint(model, ckpt_dir, device)
    model.eval()

    if args.task == "task3":
        dev_zh = {r["id"]: r for r in load_jsonl(data_root / "task1" / "zh_dev.jsonl")}
        dev_en = {r["id"]: r for r in load_jsonl(data_root / "task1" / "en_dev.jsonl")}
        pair_records = []
        for sid, zh in dev_zh.items():
            if sid in dev_en:
                pair_records.append({"id": sid, "zh": {"text": zh["text"]}, "en": {"text": dev_en[sid]["text"]}})

        loader = DataLoader(CachedPairDataset(pair_records, tokenizer, args.max_length), batch_size=args.batch_size)
        pred_zh, pred_en = [], []
        pred_em_zh, pred_em_en = [], []
        true_zh, true_en = [], []

        for batch in loader:
            zh_out = model(batch["zh_input_ids"].to(device), batch["zh_attention_mask"].to(device))
            en_out = model(batch["en_input_ids"].to(device), batch["en_attention_mask"].to(device))
            pred_zh.extend(ID2SENTIMENT[int(x)] for x in zh_out["sentiment_logits"].argmax(-1).cpu())
            pred_en.extend(ID2SENTIMENT[int(x)] for x in en_out["sentiment_logits"].argmax(-1).cpu())
            pred_em_zh.append(zh_out["emotion_probs"].cpu().numpy())
            pred_em_en.append(en_out["emotion_probs"].cpu().numpy())
            for sid in batch["id"]:
                true_zh.append(dev_zh[sid]["sentiment"]["label"])
                true_en.append(dev_en[sid]["sentiment"]["label"])

        metrics = evaluate_task3(
            pred_zh,
            pred_en,
            normalize_emotion_probs(np.vstack(pred_em_zh)),
            normalize_emotion_probs(np.vstack(pred_em_en)),
            true_zh,
            true_en,
        )
    else:
        path_map = {
            "task1_zh": data_root / "task1" / "zh_dev.jsonl",
            "task1_en": data_root / "task1" / "en_dev.jsonl",
            "task2_zh2en": data_root / "task2" / "dev_en.jsonl",
            "task2_en2zh": data_root / "task2" / "dev_zh.jsonl",
        }
        records = load_jsonl(path_map[args.task])
        loader = DataLoader(
            CachedSentimentDataset(records, tokenizer, args.max_length),
            batch_size=args.batch_size,
            collate_fn=collate_batch,
        )
        pred_labels, true_labels = [], []
        pred_em, true_em = [], []
        for batch in loader:
            out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            pred_labels.extend(ID2SENTIMENT[int(x)] for x in out["sentiment_logits"].argmax(-1).cpu())
            true_labels.extend(ID2SENTIMENT[int(x)] for x in batch["sentiment_label"].numpy())
            pred_em.append(out["emotion_probs"].cpu().numpy())
            true_em.append(batch["emotion_target"].numpy())
        metrics = evaluate_task12(
            pred_labels,
            true_labels,
            normalize_emotion_probs(np.vstack(pred_em)),
            normalize_emotion_probs(np.vstack(true_em)),
        )

    print(json.dumps({"task": args.task, **metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
