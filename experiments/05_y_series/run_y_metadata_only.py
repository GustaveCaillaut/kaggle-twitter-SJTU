#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

# Import important:
# ce fichier patche base.build_metadata_features avec les modes V2.
import run_y_experiments  # noqa: F401
import run_base as base


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def load_data(args):
    data_dir = Path(args.data_dir)
    x_train_path = Path(args.x_train) if args.x_train else data_dir / "X_train.csv"
    y_train_path = Path(args.y_train) if args.y_train else data_dir / "y_train.csv"
    x_test_path = Path(args.x_test) if args.x_test else data_dir / "X_kaggle.csv"

    print("[load]", x_train_path)
    X_train = pd.read_csv(x_train_path, low_memory=False).reset_index(drop=True)
    print("[load]", y_train_path)
    y_df = pd.read_csv(y_train_path, low_memory=False)
    print("[load]", x_test_path)
    X_test = pd.read_csv(x_test_path, low_memory=False).reset_index(drop=True)

    label_col = base.find_label_column(y_df)

    if "challenge_id" in X_train.columns and "challenge_id" in y_df.columns:
        tmp = X_train[["challenge_id"]].merge(
            y_df[["challenge_id", label_col]],
            on="challenge_id",
            how="left",
        )
        y = tmp[label_col].astype(int).values
    else:
        y = y_df[label_col].astype(int).values

    if "challenge_id" in X_test.columns:
        test_ids = X_test["challenge_id"].values
    elif "ID" in X_test.columns:
        test_ids = X_test["ID"].values
    else:
        raise ValueError("X_kaggle.csv must contain challenge_id or ID.")

    return X_train, y, X_test, test_ids


def run_metadata_only(run_id, metadata_mode, X_train, y, X_test, test_ids, args):
    out_dir = ensure_dir(Path(args.output_dir))
    run_dir = ensure_dir(out_dir / "runs" / run_id)

    print("\n" + "=" * 100)
    print("[metadata-only]", run_id, metadata_mode)
    print("=" * 100)

    X_meta_train, X_meta_test, preprocess_info = base.build_metadata_features(
        X_train,
        X_test,
        mode=metadata_mode,
        output_dir=out_dir,
        force_rebuild=args.force_metadata,
    )

    print("[metadata] shape train:", X_meta_train.shape)
    print("[metadata] shape test :", X_meta_test.shape)

    cfg = {
        "run_id": run_id,
        "model_type": "metadata_only_logistic_regression",
        "metadata_mode": metadata_mode,
        "class_weight": "balanced",
        "C": args.C,
        "seed": args.seed,
        "n_features": int(X_meta_train.shape[1]),
        "metadata_columns": preprocess_info.get("meta_columns", []),
    }
    save_json(run_dir / "config.json", cfg)

    # 5-fold CV.
    clf_cv = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        C=args.C,
        solver="liblinear",
        random_state=args.seed,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    cv_scores = cross_val_score(clf_cv, X_meta_train, y, cv=cv, scoring="accuracy")
    cv_bal_scores = cross_val_score(clf_cv, X_meta_train, y, cv=cv, scoring="balanced_accuracy")

    # Single holdout report, comparable to the DL split spirit.
    tr_idx, val_idx = train_test_split(
        np.arange(len(y)),
        test_size=args.val_fraction,
        random_state=args.seed,
        stratify=y,
    )

    clf_val = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        C=args.C,
        solver="liblinear",
        random_state=args.seed,
    )
    clf_val.fit(X_meta_train[tr_idx], y[tr_idx])
    val_preds = clf_val.predict(X_meta_train[val_idx])
    val_probs = clf_val.predict_proba(X_meta_train[val_idx])[:, 1]
    val_acc = accuracy_score(y[val_idx], val_preds)

    with open(run_dir / "validation_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Holdout validation accuracy: {val_acc}\n")
        f.write(f"CV accuracy mean/std: {cv_scores.mean()} / {cv_scores.std()}\n")
        f.write(f"CV balanced accuracy mean/std: {cv_bal_scores.mean()} / {cv_bal_scores.std()}\n\n")
        f.write("Confusion matrix:\n")
        f.write(str(confusion_matrix(y[val_idx], val_preds)))
        f.write("\n\nClassification report:\n")
        f.write(classification_report(y[val_idx], val_preds, digits=4))

    # Fit all train for submission.
    clf = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        C=args.C,
        solver="liblinear",
        random_state=args.seed,
    )
    clf.fit(X_meta_train, y)

    test_probs = clf.predict_proba(X_meta_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)

    prob_df = pd.DataFrame({
        "ID": test_ids,
        "proba_1": test_probs,
        "proba_0": 1.0 - test_probs,
        "Prediction": test_preds,
    })
    prob_path = run_dir / "probabilities.csv"
    sub_path = run_dir / "submission.csv"

    prob_df.to_csv(prob_path, index=False)
    prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)

    result_row = {
        "run_id": run_id,
        "status": "OK",
        "metadata_mode": metadata_mode,
        "n_features": int(X_meta_train.shape[1]),
        "holdout_val_acc": val_acc,
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "cv_balanced_accuracy_mean": float(cv_bal_scores.mean()),
        "cv_balanced_accuracy_std": float(cv_bal_scores.std()),
        "submission_file": str(sub_path),
        "probabilities_file": str(prob_path),
    }

    results_path = out_dir / "metadata_only_results.csv"
    pd.DataFrame([result_row]).to_csv(
        results_path,
        mode="a",
        header=not results_path.exists(),
        index=False,
    )

    (run_dir / "DONE").write_text("done\n", encoding="utf-8")

    print("[done]", run_id)
    print("[val_acc]", val_acc)
    print("[cv_acc]", cv_scores.mean(), "+/-", cv_scores.std())
    print("[submission]", sub_path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--x-train", type=str, default=None)
    p.add_argument("--y-train", type=str, default=None)
    p.add_argument("--x-test", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="outputs_y_metadata_only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--force-metadata", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    X_train, y, X_test, test_ids = load_data(args)

    # Y2: anciennes 46 metadata notebook.
    run_metadata_only(
        "Y2_metadata_only_v1_notebook_logreg",
        "notebook",
        X_train,
        y,
        X_test,
        test_ids,
        args,
    )

    # Y3: metadata V2.
    run_metadata_only(
        "Y3_metadata_only_v2_full_logreg",
        "v2_full",
        X_train,
        y,
        X_test,
        test_ids,
        args,
    )


if __name__ == "__main__":
    main()