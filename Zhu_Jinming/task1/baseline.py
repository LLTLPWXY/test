#!/usr/bin/env python
"""Train offline TF-IDF baseline (no HuggingFace download required)."""

from __future__ import annotations

import argparse

from src.baseline_sklearn import predict_baseline, train_baseline
from src.config import TrainConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["zh", "en", "both"], default="both")
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()

    langs = ["zh", "en"] if args.lang == "both" else [args.lang]
    for lang in langs:
        config = TrainConfig(lang=lang)
        if args.predict:
            out = config.output_dir / "predictions" / f"{lang}_baseline_pred.jsonl"
            predict_baseline(config, out)
        else:
            print(f"\nTraining baseline for {lang.upper()}...")
            train_baseline(config)


if __name__ == "__main__":
    main()
