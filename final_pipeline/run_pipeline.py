#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified entry point to reproduce the final Kaggle submission.

Examples:
  python run_pipeline.py --mode smoke
  python run_pipeline.py --mode train --models camu --data-dir data --out-dir outputs_final
  python run_pipeline.py --mode train-all --data-dir data --out-dir outputs_final
  python run_pipeline.py --mode blend --out-dir outputs_final
  python run_pipeline.py --mode full --data-dir data --out-dir outputs_final
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Iterable, List

from src.blend_final import create_final_submission
from src.model_registry import DEFAULT_MODEL_ORDER, MODEL_REGISTRY, FINAL_WEIGHTS
from src.smoke_test import run_smoke

MODEL_MODULES = {
    "camu": "models.model_camu",
    "tx11": "models.model_tx11",
    "tx26": "models.model_tx26",
    "c12": "models.model_c12",
    "c15": "models.model_c15",
}


def expand_models(models: Iterable[str]) -> List[str]:
    models = list(models)
    if not models or "all" in models:
        return list(DEFAULT_MODEL_ORDER)
    out = []
    for m in models:
        if m not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {m}. Choices: {sorted(MODEL_REGISTRY)} or all")
        if m not in out:
            out.append(m)
    return out


def train_models(args, models: List[str]) -> None:
    for i, model_key in enumerate(models, start=1):
        spec = MODEL_REGISTRY[model_key]
        print("\n" + "#" * 100)
        print(f"# [{i}/{len(models)}] {model_key} — {spec['pretty_name']}")
        print("#" * 100)
        module = importlib.import_module(MODEL_MODULES[model_key])
        module.train(args)


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument(
        "--mode",
        choices=["train", "train-all", "blend", "full", "smoke", "list-models"],
        required=True,
        help="train: train the requested models; train-all: all 5; blend: final blend only; full: train-all + blend; smoke: quick check without real data.",
    )
    p.add_argument("--models", nargs="*", default=["all"], help="Models to train: camu tx11 tx26 c12 c15, or all.")
    p.add_argument("--data-dir", type=str, default="data", help="Folder containing X_train.csv, y_train.csv, X_kaggle.csv.")
    p.add_argument("--out-dir", type=str, default="outputs_final", help="Folder for intermediate and final outputs.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=None, help="Override epochs (Transformers only).")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size (Transformers only).")
    p.add_argument("--grad-accum-steps", type=int, default=None, help="Override gradient accumulation (Transformers only).")
    p.add_argument("--limit", type=int, default=None, help="Quick debug on a subset (Transformers only, not available for C12/C15).")
    p.add_argument("--offline", action="store_true", help="Load Transformers with local_files_only=True.")
    p.add_argument("--save-models", action="store_true", help="Keep the Transformer fold checkpoints.")
    p.add_argument("--force", action="store_true", help="Retrain even if a DONE marker exists.")
    p.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "list-models":
        print("Available models:")
        for k in DEFAULT_MODEL_ORDER:
            spec = MODEL_REGISTRY[k]
            print(f"  {k:4s} -> {spec['run_id']:30s} | {spec['pretty_name']} | weight={FINAL_WEIGHTS[k]:.10f}")
        return

    if args.mode == "smoke":
        run_smoke(Path(args.out_dir) / "smoke")
        return

    if args.mode in {"train", "train-all", "full"}:
        models = list(DEFAULT_MODEL_ORDER) if args.mode in {"train-all", "full"} else expand_models(args.models)
        train_models(args, models)

    if args.mode in {"blend", "full"}:
        create_final_submission(out_dir=args.out_dir, blend_dir=Path(args.out_dir).resolve() / "final_blend", clean=True)


if __name__ == "__main__":
    main()
