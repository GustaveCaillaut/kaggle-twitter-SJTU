#!/usr/bin/env python3
"""
Influencer vs Observer — CSV entry point
========================================

Version modifiée pour utiliser directement les CSV :

    data/X_train.csv
    data/y_train.csv
    data/X_kaggle.csv

Train:
    python main.py train --data-dir data --up-to P4 --user-agg --user-weight --calibrate \
      --tune --tune-iters 20 --model-dir models_best_csv

Predict:
    python main.py predict --data-dir data --model-dir models_best_csv \
      --out models_best_csv/submission.csv \
      --proba-out models_best_csv/probabilities.csv
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaggle_src.pipeline import Pipeline, STAGES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _default_train_file(data_dir: str) -> str:
    csv = os.path.join(data_dir, "X_train.csv")
    if os.path.exists(csv):
        return csv
    return csv


def _default_label_file(data_dir: str) -> str:
    csv = os.path.join(data_dir, "y_train.csv")
    if os.path.exists(csv):
        return csv
    return csv


def _default_test_file(data_dir: str) -> str:
    csv = os.path.join(data_dir, "X_kaggle.csv")
    if os.path.exists(csv):
        return csv
    return csv


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", default=os.path.join(HERE, "data"),
                        help="folder holding X_train.csv / y_train.csv / X_kaggle.csv")
    common.add_argument("--model-dir", default=os.path.join(HERE, "models"))
    common.add_argument("--limit", type=int, default=None,
                        help="cap number of rows (debug/smoke test)")
    common.add_argument("--quiet", action="store_true")

    t = sub.add_parser("train", parents=[common], help="train up to a stage")
    t.add_argument("--up-to", default="P3", choices=STAGES,
                   help="highest stage to run (default P3)")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--use-camembert", action="store_true",
                   help="also try CamemBERT at P2 (needs torch+transformers+GPU)")
    t.add_argument("--fusion", default="stack", choices=["stack", "early"],
                   help="P3 fusion: 'stack' (text proba) or 'early' (dense embedding + meta)")
    t.add_argument("--emb-dim", type=int, default=200,
                   help="text embedding size for --fusion early (svd only)")
    t.add_argument("--text-embed", default="auto",
                   choices=["auto", "svd", "camembert"],
                   help="embedder for --fusion early")
    t.add_argument("--camembert-model", default="camembert-base",
                   help="HF model for --text-embed camembert")
    t.add_argument("--user-agg", action="store_true",
                   help="add per-user aggregated features")
    t.add_argument("--tune", action="store_true",
                   help="random search of LightGBM/HGB hyperparameters under grouped CV")
    t.add_argument("--tune-iters", type=int, default=12)
    t.add_argument("--user-weight", action="store_true",
                   help="weight rows by 1/u_ntweets so every user counts equally")
    t.add_argument("--calibrate", action="store_true",
                   help="pick the decision threshold from OOF instead of 0.5")
    t.add_argument("--train-file", default=None,
                   help="CSV train file. Default: <data-dir>/X_train.csv")
    t.add_argument("--label-file", default=None,
                   help="CSV label file. Default: <data-dir>/y_train.csv")

    p = sub.add_parser("predict", parents=[common], help="predict with saved models")
    p.add_argument("--out", default=os.path.join(HERE, "submission.csv"))
    p.add_argument("--proba-out", default=None,
                   help="optional path for full probability CSV. Default: <out>_probabilities.csv")
    p.add_argument("--test-file", default=None,
                   help="CSV test file. Default: <data-dir>/X_kaggle.csv")

    args = ap.parse_args()
    verbose = not args.quiet

    if args.cmd == "train":
        train_path = args.train_file or _default_train_file(args.data_dir)
        label_path = args.label_file or _default_label_file(args.data_dir)
        pipe = Pipeline(model_dir=args.model_dir, n_splits=args.folds,
                        seed=args.seed, use_camembert=args.use_camembert,
                        fusion=args.fusion, emb_dim=args.emb_dim,
                        emb_method=args.text_embed,
                        camembert_model=args.camembert_model,
                        user_agg=args.user_agg, tune=args.tune,
                        tune_iters=args.tune_iters, user_weight=args.user_weight,
                        calibrate=args.calibrate, verbose=verbose)
        pipe.run(train_path, up_to=args.up_to, limit=args.limit,
                 label_path=label_path)

    elif args.cmd == "predict":
        test_path = args.test_file or _default_test_file(args.data_dir)
        pipe = Pipeline(model_dir=args.model_dir, verbose=verbose)
        pipe.predict(test_path, out_path=args.out, limit=args.limit,
                     proba_out_path=args.proba_out)


if __name__ == "__main__":
    main()
