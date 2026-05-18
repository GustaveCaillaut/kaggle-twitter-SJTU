#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_identifier_leakage.py

Analyse des colonnes d'identifiants / noms / URLs pour détecter un signal simple
potentiellement exploitable : mêmes utilisateurs en train/test, noms ou URLs
fortement prédictifs, propagation de labels par identifiant, etc.

À lancer depuis la racine du projet :

    python check_identifier_leakage.py \
      --data-dir data \
      --output-dir leakage_report

Sorties :
    leakage_report/id_leakage_report.csv
    leakage_report/top_id_columns.txt
    leakage_report/generated_submissions.json
    leakage_report/submission_majority_by_<feature>.csv    si coverage test suffisante
    leakage_report/probabilities_majority_by_<feature>.csv
"""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

EMPTY = {"", "nan", "none", "null", "[]", "{}", "na", "n/a", "<na>"}


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def find_label_column(y_df: pd.DataFrame) -> str:
    candidates = ["label", "Label", "target", "Target", "y", "Y", "class", "Class", "prediction", "Prediction"]
    for c in candidates:
        if c in y_df.columns:
            return c
    non_id_cols = [c for c in y_df.columns if c.lower() not in {"challenge_id", "id"}]
    if len(non_id_cols) == 1:
        return non_id_cols[0]
    return y_df.columns[-1]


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

    label_col = find_label_column(y_df)
    print("[label_col]", label_col)

    if "challenge_id" in X_train.columns and "challenge_id" in y_df.columns:
        tmp = X_train[["challenge_id"]].merge(
            y_df[["challenge_id", label_col]],
            on="challenge_id",
            how="left",
        )
        if tmp[label_col].isna().any():
            raise ValueError("Some X_train challenge_id values did not match y_train.")
        y = tmp[label_col].astype(int).to_numpy()
    else:
        y = y_df[label_col].astype(int).to_numpy()

    if len(y) != len(X_train):
        raise ValueError(f"len(y)={len(y)} but len(X_train)={len(X_train)}")

    if "challenge_id" in X_test.columns:
        test_ids = X_test["challenge_id"].to_numpy()
    elif "ID" in X_test.columns:
        test_ids = X_test["ID"].to_numpy()
    else:
        test_ids = np.arange(len(X_test))

    print(f"[data] X_train={X_train.shape}, y={y.shape}, X_test={X_test.shape}, y_mean={y.mean():.4f}")
    return X_train, y, X_test, test_ids


def clean_value_series(s: pd.Series) -> pd.Series:
    out = (
        s.astype("object")
        .where(s.notna(), "")
        .astype(str)
        .map(html.unescape)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )
    out = out.mask(out.isin(EMPTY), "")
    return out


def extract_domain_value(x: str) -> str:
    x = str(x).strip()
    if not x or x.lower() in EMPTY:
        return ""
    x = html.unescape(x)
    m = re.search(r'href=["\']([^"\']+)["\']', x)
    if m:
        x = m.group(1)
    if not re.match(r"^[a-z]+://", x, flags=re.I):
        x = "http://" + x
    try:
        netloc = urlparse(x).netloc.lower()
        netloc = netloc.split("@")[-1]
        netloc = netloc.split(":")[0]
        netloc = re.sub(r"^www\.", "", netloc)
        return "" if netloc in EMPTY else netloc
    except Exception:
        return ""


def extract_url_domain_series(s: pd.Series) -> pd.Series:
    raw = s.astype("object").where(s.notna(), "").astype(str)
    return raw.map(extract_domain_value).astype(str).str.lower().mask(lambda x: x.isin(EMPTY), "")


def source_client_value(x) -> str:
    if pd.isna(x):
        return ""
    x = html.unescape(str(x))
    m = re.search(r">([^<]+)<", x)
    if m:
        return m.group(1).strip().lower()
    x = re.sub(r"<.*?>", " ", x)
    x = re.sub(r"\s+", " ", x).strip().lower()
    return "" if x in EMPTY else x


def source_client_series(s: pd.Series) -> pd.Series:
    return s.map(source_client_value).astype(str)


def candidate_columns(df: pd.DataFrame) -> list[str]:
    patterns = [
        r"\bid\b", r"id_str", r"screen_name", r"\bname\b", r"\buser\b",
        r"author", r"url", r"uri", r"profile", r"location", r"source",
        r"domain", r"email", r"permalink",
    ]
    rx = re.compile("|".join(patterns), flags=re.I)
    cols = []
    for c in df.columns:
        cl = c.lower()
        if cl in {"created_at", "user.created_at", "challenge_id", "id"}:
            continue
        if rx.search(c):
            cols.append(c)
    for c in ["source", "lang", "user.lang", "place.country_code", "place.place_type"]:
        if c in df.columns and c not in cols:
            cols.append(c)
    return cols


def build_variants_for_col(col: str, train_df: pd.DataFrame, test_df: pd.DataFrame):
    variants = []
    if col not in train_df.columns and col not in test_df.columns:
        return variants

    tr_raw = train_df[col] if col in train_df.columns else pd.Series([""] * len(train_df), index=train_df.index)
    te_raw = test_df[col] if col in test_df.columns else pd.Series([""] * len(test_df), index=test_df.index)

    tr = clean_value_series(tr_raw)
    te = clean_value_series(te_raw)
    variants.append((col, tr, te))

    cl = col.lower()
    if any(k in cl for k in ["url", "uri", "profile_image", "profile_banner", "permalink"]):
        variants.append((col + "__domain", extract_url_domain_series(tr_raw), extract_url_domain_series(te_raw)))
    if cl.endswith("source") or cl == "source":
        variants.append((col + "__client", source_client_series(tr_raw), source_client_series(te_raw)))
    return variants


def majority_map(values: pd.Series, y: np.ndarray):
    df = pd.DataFrame({"v": values.to_numpy(), "y": y})
    df = df[df["v"] != ""]
    if df.empty:
        return {}, {}, {}
    stats = df.groupby("v")["y"].agg(["mean", "count"])
    pred_map = (stats["mean"] >= 0.5).astype(int).to_dict()
    mean_map = stats["mean"].to_dict()
    count_map = stats["count"].astype(int).to_dict()
    return pred_map, mean_map, count_map


def cv_majority_score(values: pd.Series, y: np.ndarray, n_splits: int = 5, seed: int = 42):
    values = values.reset_index(drop=True)
    y = np.asarray(y).astype(int)
    majority_global = int(np.mean(y) >= 0.5)
    pred_all = np.full(len(y), majority_global, dtype=int)
    covered_all = np.zeros(len(y), dtype=bool)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for tr_idx, va_idx in skf.split(np.arange(len(y)), y):
        pred_map, _, _ = majority_map(values.iloc[tr_idx], y[tr_idx])
        preds = []
        cov = []
        for v in values.iloc[va_idx]:
            if v != "" and v in pred_map:
                preds.append(pred_map[v])
                cov.append(True)
            else:
                preds.append(majority_global)
                cov.append(False)
        pred_all[va_idx] = preds
        covered_all[va_idx] = cov

    out = {
        "cv_acc_all_with_baseline": float(accuracy_score(y, pred_all)),
        "cv_bal_acc_all_with_baseline": float(balanced_accuracy_score(y, pred_all)),
        "cv_coverage": float(covered_all.mean()),
        "cv_acc_covered": np.nan,
        "cv_bal_acc_covered": np.nan,
    }
    if covered_all.any():
        out["cv_acc_covered"] = float(accuracy_score(y[covered_all], pred_all[covered_all]))
        out["cv_bal_acc_covered"] = float(balanced_accuracy_score(y[covered_all], pred_all[covered_all]))
    return out


def holdout_majority_score(values: pd.Series, y: np.ndarray, val_fraction: float = 0.15, seed: int = 42):
    idx = np.arange(len(y))
    tr_idx, va_idx = train_test_split(idx, test_size=val_fraction, stratify=y, random_state=seed)
    majority_global = int(np.mean(y[tr_idx]) >= 0.5)
    pred_map, _, _ = majority_map(values.iloc[tr_idx], y[tr_idx])

    preds, covered = [], []
    for v in values.iloc[va_idx]:
        if v != "" and v in pred_map:
            preds.append(pred_map[v])
            covered.append(True)
        else:
            preds.append(majority_global)
            covered.append(False)
    preds = np.asarray(preds, dtype=int)
    covered = np.asarray(covered, dtype=bool)
    out = {
        "holdout_acc_all": float(accuracy_score(y[va_idx], preds)),
        "holdout_bal_acc_all": float(balanced_accuracy_score(y[va_idx], preds)),
        "holdout_coverage": float(covered.mean()),
        "holdout_acc_covered": np.nan,
    }
    if covered.any():
        out["holdout_acc_covered"] = float(accuracy_score(y[va_idx][covered], preds[covered]))
    return out


def purity_stats(values: pd.Series, y: np.ndarray):
    df = pd.DataFrame({"v": values.to_numpy(), "y": np.asarray(y).astype(int)})
    df = df[df["v"] != ""]
    if df.empty:
        return {"train_values_repeated": 0, "train_repeated_rows": 0, "mean_value_purity_repeated": np.nan, "conflicting_value_count": 0}
    g = df.groupby("v")["y"].agg(["mean", "count"])
    rep = g[g["count"] >= 2]
    if rep.empty:
        return {"train_values_repeated": 0, "train_repeated_rows": 0, "mean_value_purity_repeated": np.nan, "conflicting_value_count": 0}
    purity = np.maximum(rep["mean"], 1.0 - rep["mean"])
    conflicting = ((rep["mean"] > 0) & (rep["mean"] < 1)).sum()
    return {
        "train_values_repeated": int(len(rep)),
        "train_repeated_rows": int(rep["count"].sum()),
        "mean_value_purity_repeated": float(purity.mean()),
        "conflicting_value_count": int(conflicting),
    }


def train_test_overlap_stats(train_values: pd.Series, test_values: pd.Series):
    tr_non = train_values[train_values != ""]
    te_non = test_values[test_values != ""]
    tr_set = set(tr_non.unique())
    te_set = set(te_non.unique())
    overlap = tr_set & te_set
    test_seen_mask = test_values.isin(overlap) & test_values.ne("")
    train_seen_mask = train_values.isin(overlap) & train_values.ne("")
    return {
        "train_nonempty_rate": float(train_values.ne("").mean()),
        "test_nonempty_rate": float(test_values.ne("").mean()),
        "train_unique_nonempty": int(len(tr_set)),
        "test_unique_nonempty": int(len(te_set)),
        "overlap_unique": int(len(overlap)),
        "overlap_unique_frac_test": float(len(overlap) / max(len(te_set), 1)),
        "test_rows_seen_in_train": int(test_seen_mask.sum()),
        "test_rows_seen_in_train_rate": float(test_seen_mask.mean()),
        "train_rows_with_test_value": int(train_seen_mask.sum()),
        "train_rows_with_test_value_rate": float(train_seen_mask.mean()),
    }


def make_submission_by_col(variant_name, train_values, test_values, y, test_ids, out_dir, min_test_coverage=0.05):
    pred_map, mean_map, _ = majority_map(train_values, y)
    global_mean = float(np.mean(y))
    global_pred = int(global_mean >= 0.5)
    preds, probs, covered = [], [], []
    for v in test_values:
        if v != "" and v in pred_map:
            preds.append(pred_map[v])
            probs.append(mean_map[v])
            covered.append(True)
        else:
            preds.append(global_pred)
            probs.append(global_mean)
            covered.append(False)
    covered = np.asarray(covered, dtype=bool)
    coverage = float(covered.mean())
    if coverage < min_test_coverage:
        return None

    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", variant_name)[:120]
    sub_path = out_dir / f"submission_majority_by_{safe}.csv"
    prob_path = out_dir / f"probabilities_majority_by_{safe}.csv"
    prob_arr = np.asarray(probs, dtype=float)
    prob_df = pd.DataFrame({
        "ID": test_ids,
        "proba_1": prob_arr,
        "proba_0": 1.0 - prob_arr,
        "Prediction": preds,
        "covered_by_train_value": covered.astype(int),
        "feature_value": test_values.to_numpy(),
    })
    prob_df.to_csv(prob_path, index=False)
    prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)
    return {"variant": variant_name, "coverage": coverage, "submission": str(sub_path), "probabilities": str(prob_path)}


def analyze(args):
    out_dir = ensure_dir(args.output_dir)
    X_train, y, X_test, test_ids = load_data(args)
    cols = candidate_columns(X_train)
    print(f"[candidates] {len(cols)} columns")
    for c in cols:
        print("  ", c)

    rows, submissions = [], []
    baseline_acc = max(float(np.mean(y)), 1.0 - float(np.mean(y)))

    for col in cols:
        for variant_name, tr_values, te_values in build_variants_for_col(col, X_train, X_test):
            if tr_values.ne("").mean() < args.min_train_nonempty and te_values.ne("").mean() < args.min_test_nonempty:
                continue
            print(f"\n[analyze] {variant_name}")
            overlap = train_test_overlap_stats(tr_values, te_values)
            purity = purity_stats(tr_values, y)
            cv = cv_majority_score(tr_values, y, n_splits=args.cv_folds, seed=args.seed)
            hold = holdout_majority_score(tr_values, y, val_fraction=args.val_fraction, seed=args.seed)
            row = {"variant": variant_name, "base_col": col, **overlap, **purity, **cv, **hold}
            acc_cov = row.get("cv_acc_covered", np.nan)
            if pd.isna(acc_cov):
                acc_cov = 0.0
            row["suspicion_score"] = row["test_rows_seen_in_train_rate"] * max(0.0, float(acc_cov) - baseline_acc)
            rows.append(row)

            if overlap["test_rows_seen_in_train_rate"] >= args.save_overlap_min_coverage:
                safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", variant_name)[:120]
                overlap_values = sorted(set(tr_values[tr_values != ""].unique()) & set(te_values[te_values != ""].unique()))
                ov_df = pd.DataFrame({"value": overlap_values})
                ov_df["train_count"] = ov_df["value"].map(tr_values.value_counts()).fillna(0).astype(int)
                ov_df["test_count"] = ov_df["value"].map(te_values.value_counts()).fillna(0).astype(int)
                _, mean_map, _ = majority_map(tr_values, y)
                ov_df["train_label_mean"] = ov_df["value"].map(mean_map)
                ov_df.to_csv(out_dir / f"test_overlap_values_{safe}.csv", index=False)

            sub_info = make_submission_by_col(
                variant_name=variant_name,
                train_values=tr_values,
                test_values=te_values,
                y=y,
                test_ids=test_ids,
                out_dir=out_dir,
                min_test_coverage=args.make_submission_min_coverage,
            )
            if sub_info is not None:
                submissions.append(sub_info)

    report = pd.DataFrame(rows)
    if report.empty:
        print("[done] no candidate produced rows.")
        return

    report = report.sort_values(
        by=["suspicion_score", "test_rows_seen_in_train_rate", "cv_acc_all_with_baseline"],
        ascending=False,
    )
    report_path = out_dir / "id_leakage_report.csv"
    report.to_csv(report_path, index=False)
    with open(out_dir / "generated_submissions.json", "w", encoding="utf-8") as f:
        json.dump(submissions, f, indent=2, ensure_ascii=False)

    top_path = out_dir / "top_id_columns.txt"
    display_cols = [
        "variant", "test_rows_seen_in_train_rate", "overlap_unique",
        "cv_acc_all_with_baseline", "cv_coverage", "cv_acc_covered",
        "holdout_acc_all", "holdout_coverage", "mean_value_purity_repeated",
        "conflicting_value_count", "suspicion_score",
    ]
    with open(top_path, "w", encoding="utf-8") as f:
        f.write("Top suspicious identifier-like columns\n")
        f.write("=" * 80 + "\n\n")
        f.write(report[display_cols].head(args.top_k).to_string(index=False))
        f.write("\n\nGenerated submissions:\n")
        for s in submissions:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print("\n" + "=" * 100)
    print("[TOP]")
    print("=" * 100)
    print(report[display_cols].head(args.top_k).to_string(index=False))
    print("\n[files]")
    print("  report:", report_path)
    print("  top   :", top_path)
    print("  submissions:", out_dir / "generated_submissions.json")
    if submissions:
        print("\nGenerated majority-propagation submissions:")
        for s in submissions[:20]:
            print(f"  {s['variant']} coverage={s['coverage']:.3f} -> {s['submission']}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--x-train", type=str, default=None)
    p.add_argument("--y-train", type=str, default=None)
    p.add_argument("--x-test", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="leakage_report")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--min-train-nonempty", type=float, default=0.001)
    p.add_argument("--min-test-nonempty", type=float, default=0.001)
    p.add_argument("--save-overlap-min-coverage", type=float, default=0.01)
    p.add_argument("--make-submission-min-coverage", type=float, default=0.05)
    return p.parse_args()


if __name__ == "__main__":
    analyze(parse_args())
