#!/usr/bin/env python
"""Train both Chinese and English Task1 models sequentially."""

from __future__ import annotations

import argparse

from src.config import TrainConfig
from src.train import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--num_epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    for lang in ["zh", "en"]:
        print(f"\n{'=' * 60}\nTraining {lang.upper()} model\n{'=' * 60}")
        config = TrainConfig.for_lang(
            lang=lang,
            model_name=args.model_name,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
        )
        result = train(config)
        print(f"{lang.upper()} best official score: {result['best_score']:.4f}")


if __name__ == "__main__":
    main()
