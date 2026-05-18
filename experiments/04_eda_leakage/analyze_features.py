#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import run_notebook_style_transformer_sweep as base


try:
    from scipy.stats import ks_2samp
except Exception:
    ks_2samp = None


EMPTY_STRINGS = {"", "nan", "none", "[]", "{}"}


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_filename(x: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(x))[:120]


def short(x, max_len: int = 120) -> str:
    s = str(x)
    s = s.replace("\n", "\\n")
    return s[:max_len] + ("..." if len(s) > max_len else "")


def nonempty_mask(s: pd.Series) -> pd.Series:
    ss = s.astype("object")
    as_str = ss.astype(str).str.strip().str.lower()
    return ss.notna() & ~as_str.isin(EMPTY_STRINGS)


def top_value_and_freq(s: pd.Series):
    if len(s) == 0:
        return "", np.nan
    vals = s.astype("object").where(s.notna(), "__NA__").astype(str)
    vc = vals.value_counts(dropna=False, normalize=True)
    if len(vc) == 0:
        return "", np.nan
    return short(vc.index[0]), float(vc.iloc[0])


def safe_auc(y, x):
    y = np.asarray(y).astype(int)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return np.nan, np.nan
    if len(np.unique(x[ok])) < 2 or len(np.unique(y[ok])) < 2:
        return np.nan, np.nan
    try:
        auc = float(roc_auc_score(y[ok], x[ok]))
        return auc, max(auc, 1.0 - auc)
    except Exception:
        return np.nan, np.nan


def safe_corr(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    if np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def safe_ks(x1, x2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x2 = x2[np.isfinite(x2)]
    if ks_2samp is None or len(x1) < 2 or len(x2) < 2:
        return np.nan
    try:
        return float(ks_2samp(x1, x2).statistic)
    except Exception:
        return np.nan


def standardized_mean_diff(x_train, x_test):
    x_train = np.asarray(x_train, dtype=float)
    x_test = np.asarray(x_test, dtype=float)
    x_train = x_train[np.isfinite(x_train)]
    x_test = x_test[np.isfinite(x_test)]
    if len(x_train) == 0 or len(x_test) == 0:
        return np.nan
    denom = math.sqrt(0.5 * (np.var(x_train) + np.var(x_test)))
    if denom <= 1e-12:
        return np.nan
    return float((np.mean(x_train) - np.mean(x_test)) / denom)


def feature_family(c: str) -> str:
    if c == "source_freq":
        return "source_freq"
    if "quoted_status" in c:
        return "quoted_status"
    if c.startswith("log1p__user.") or c.startswith("bool__user.") or c.startswith("has__user."):
        return "user"
    if c.startswith("has__entities."):
        return "entities_presence"
    if c.startswith("has__in_reply"):
        return "reply_presence"
    if c.startswith("has__place") or c.startswith("has__geo") or c.startswith("has__coordinates"):
        return "geo_presence"
    if c.startswith("log1p__"):
        return "tweet_counts"
    if c.startswith("bool__"):
        return "tweet_bool"
    if c.startswith("has__"):
        return "other_presence"
    if c in {
        "text_len", "text_word_count", "text_hashtag_count",
        "text_mention_count", "text_url_count", "bio_len", "bio_word_count"
    }:
        return "text_stats"
    if c in {"tweet_hour", "tweet_dayofweek", "log1p_account_age_days"}:
        return "time_account_age"
    return "other"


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
        if tmp[label_col].isna().any():
            raise ValueError("Some train rows did not receive a label after challenge_id merge.")
        y = tmp[label_col].astype(int).values
    else:
        y = y_df[label_col].astype(int).values

    if len(y) != len(X_train):
        raise ValueError(f"len(y)={len(y)} but len(X_train)={len(X_train)}")

    return X_train, y, X_test, label_col


def profile_raw_columns(X_train, y, X_test, out_dir):
    rows = []
    all_cols = sorted(set(X_train.columns) | set(X_test.columns))

    for c in all_cols:
        tr = X_train[c] if c in X_train.columns else pd.Series([np.nan] * len(X_train))
        te = X_test[c] if c in X_test.columns else pd.Series([np.nan] * len(X_test))

        tr_top, tr_top_freq = top_value_and_freq(tr)
        te_top, te_top_freq = top_value_and_freq(te)

        tr_presence = nonempty_mask(tr)
        te_presence = nonempty_mask(te)

        present_rate_train = float(tr_presence.mean())
        present_rate_test = float(te_presence.mean())

        label_rate_present = np.nan
        label_rate_absent = np.nan
        label_delta_present_absent = np.nan

        if tr_presence.nunique() > 1:
            if tr_presence.sum() > 0:
                label_rate_present = float(np.mean(y[tr_presence.values]))
            if (~tr_presence).sum() > 0:
                label_rate_absent = float(np.mean(y[(~tr_presence).values]))
            if np.isfinite(label_rate_present) and np.isfinite(label_rate_absent):
                label_delta_present_absent = label_rate_present - label_rate_absent

        numeric_tr = pd.to_numeric(tr, errors="coerce")
        numeric_te = pd.to_numeric(te, errors="coerce")
        numeric_non_na_rate = float(numeric_tr.notna().mean())

        rows.append({
            "column": c,
            "in_train": c in X_train.columns,
            "in_test": c in X_test.columns,
            "train_dtype": str(tr.dtype),
            "test_dtype": str(te.dtype),
            "train_missing_rate": float(tr.isna().mean()),
            "test_missing_rate": float(te.isna().mean()),
            "train_present_rate_nonempty": present_rate_train,
            "test_present_rate_nonempty": present_rate_test,
            "present_rate_shift_abs": abs(present_rate_train - present_rate_test),
            "train_nunique_dropna": int(tr.nunique(dropna=True)),
            "test_nunique_dropna": int(te.nunique(dropna=True)),
            "train_top_value": tr_top,
            "train_top_freq": tr_top_freq,
            "test_top_value": te_top,
            "test_top_freq": te_top_freq,
            "train_constant_exact": int(tr.nunique(dropna=False) <= 1),
            "train_quasi_constant_995": int(tr_top_freq >= 0.995 if np.isfinite(tr_top_freq) else 0),
            "numeric_parse_non_na_rate_train": numeric_non_na_rate,
            "numeric_mean_train": float(numeric_tr.mean()) if numeric_tr.notna().any() else np.nan,
            "numeric_mean_test": float(numeric_te.mean()) if numeric_te.notna().any() else np.nan,
            "label_rate_if_present": label_rate_present,
            "label_rate_if_absent": label_rate_absent,
            "label_delta_present_minus_absent": label_delta_present_absent,
            "abs_label_delta_presence": abs(label_delta_present_absent) if np.isfinite(label_delta_present_absent) else np.nan,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "raw_column_profile.csv", index=False)

    df.sort_values("train_missing_rate", ascending=False).head(80).to_csv(
        out_dir / "raw_top_missing_columns.csv", index=False
    )
    df.sort_values("present_rate_shift_abs", ascending=False).head(80).to_csv(
        out_dir / "raw_top_train_test_presence_shift.csv", index=False
    )
    df[df["train_quasi_constant_995"] == 1].sort_values("train_top_freq", ascending=False).to_csv(
        out_dir / "raw_quasi_constant_995.csv", index=False
    )
    df.sort_values("abs_label_delta_presence", ascending=False).head(80).to_csv(
        out_dir / "raw_top_presence_label_signal.csv", index=False
    )

    return df


def categorical_report_for_column(X_train, y, X_test, col, out_dir, top_k=80):
    if col not in X_train.columns and col not in X_test.columns:
        return None

    if col == "__source_client":
        tr = X_train["source"].map(base.parse_source_client) if "source" in X_train.columns else pd.Series(["MISSING"] * len(X_train))
        te = X_test["source"].map(base.parse_source_client) if "source" in X_test.columns else pd.Series(["MISSING"] * len(X_test))
    else:
        tr = X_train[col] if col in X_train.columns else pd.Series([np.nan] * len(X_train))
        te = X_test[col] if col in X_test.columns else pd.Series([np.nan] * len(X_test))

    tr_val = tr.astype("object").where(nonempty_mask(tr), "MISSING").astype(str)
    te_val = te.astype("object").where(nonempty_mask(te), "MISSING").astype(str)

    train_counts = tr_val.value_counts(dropna=False)
    test_counts = te_val.value_counts(dropna=False)

    label_means = pd.DataFrame({"value": tr_val, "y": y}).groupby("value")["y"].agg(["mean", "count"])
    values = sorted(set(train_counts.index) | set(test_counts.index),
                    key=lambda v: train_counts.get(v, 0) + test_counts.get(v, 0),
                    reverse=True)

    rows = []
    for v in values[:top_k]:
        rows.append({
            "column": col,
            "value": short(v),
            "train_count": int(train_counts.get(v, 0)),
            "train_rate": float(train_counts.get(v, 0) / len(X_train)),
            "test_count": int(test_counts.get(v, 0)),
            "test_rate": float(test_counts.get(v, 0) / len(X_test)),
            "train_test_rate_diff": float(train_counts.get(v, 0) / len(X_train) - test_counts.get(v, 0) / len(X_test)),
            "label_mean_train": float(label_means.loc[v, "mean"]) if v in label_means.index else np.nan,
            "label_count_train": int(label_means.loc[v, "count"]) if v in label_means.index else 0,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"categorical_{safe_filename(col)}.csv", index=False)
    return df


def make_categorical_reports(X_train, y, X_test, out_dir):
    cols = [
        "__source_client",
        "source",
        "lang",
        "user.lang",
        "user.verified",
        "user.default_profile",
        "user.default_profile_image",
        "user.geo_enabled",
        "is_quote_status",
        "possibly_sensitive",
        "truncated",
    ]

    made = {}
    for c in cols:
        df = categorical_report_for_column(X_train, y, X_test, c, out_dir)
        if df is not None:
            made[c] = df
    return made


def clean_metadata_frame(df):
    return df.replace([np.inf, -np.inf], np.nan).fillna(0)


def profile_metadata_features(X_train, y, X_test, out_dir):
    X_train2 = base.add_notebook_text_columns(X_train)
    X_test2 = base.add_notebook_text_columns(X_test)

    train_feat_raw, test_feat_raw, info = base.build_base_metadata_frame(X_train2, X_test2)

    nunique = train_feat_raw.nunique(dropna=False)
    base_keep = nunique[nunique > 1].index.tolist()

    modes = [
        "notebook",
        "core",
        "no_quoted",
        "numeric_bool",
        "numeric_only",
        "presence_textstats",
        "textstats_only",
        "none",
    ]

    selected_by_mode = {
        mode: base.select_metadata_columns(base_keep, mode)
        for mode in modes
    }

    with open(out_dir / "metadata_columns_by_mode.json", "w", encoding="utf-8") as f:
        json.dump(selected_by_mode, f, indent=2, ensure_ascii=False)

    with open(out_dir / "source_freq_train.json", "w", encoding="utf-8") as f:
        json.dump(info.get("source_freq", {}), f, indent=2, ensure_ascii=False)

    pd.DataFrame([
        {"mode": mode, "n_columns": len(cols)}
        for mode, cols in selected_by_mode.items()
    ]).to_csv(out_dir / "metadata_mode_column_counts.csv", index=False)

    train_feat = clean_metadata_frame(train_feat_raw.reindex(columns=base_keep, fill_value=0))
    test_feat = clean_metadata_frame(test_feat_raw.reindex(columns=base_keep, fill_value=0))

    notebook_cols = selected_by_mode["notebook"]
    train_nb = train_feat[notebook_cols]
    test_nb = test_feat[notebook_cols]

    discrete_mask = np.array([train_nb[c].nunique(dropna=False) <= 10 for c in notebook_cols], dtype=bool)
    try:
        mi_values = mutual_info_classif(
            train_nb.values,
            y,
            discrete_features=discrete_mask,
            random_state=42,
        )
        mi_map = dict(zip(notebook_cols, mi_values))
    except Exception as e:
        print("[warning] mutual_info_classif failed:", repr(e))
        mi_map = {c: np.nan for c in notebook_cols}

    rows = []
    domain_y = np.concatenate([np.zeros(len(train_nb)), np.ones(len(test_nb))])

    for c in notebook_cols:
        xtr = train_nb[c].astype(float).values
        xte = test_nb[c].astype(float).values

        top_val, top_freq = top_value_and_freq(train_nb[c])
        label_auc, label_auc_abs = safe_auc(y, xtr)
        domain_auc, domain_auc_abs = safe_auc(domain_y, np.concatenate([xtr, xte]))
        corr = safe_corr(y, xtr)
        ks_train_test = safe_ks(xtr, xte)
        smd = standardized_mean_diff(xtr, xte)

        x0 = xtr[y == 0]
        x1 = xtr[y == 1]

        flags = []
        if top_freq >= 0.995:
            flags.append("quasi_constant_995")
        if np.isfinite(label_auc_abs) and label_auc_abs >= 0.60:
            flags.append("high_label_auc")
        if np.isfinite(domain_auc_abs) and domain_auc_abs >= 0.60:
            flags.append("train_test_shift_auc")
        if np.isfinite(abs(smd)) and abs(smd) >= 0.25:
            flags.append("train_test_shift_smd")
        if np.isfinite(ks_train_test) and ks_train_test >= 0.10:
            flags.append("train_test_shift_ks")
        if "source" in c.lower() or "lang" in c.lower():
            flags.append("source_or_lang")
        if ("high_label_auc" in flags) and any(f.startswith("train_test_shift") for f in flags):
            flags.append("suspicious_label_plus_shift")

        rows.append({
            "feature": c,
            "family": feature_family(c),
            "train_mean": float(np.mean(xtr)),
            "test_mean": float(np.mean(xte)),
            "train_std": float(np.std(xtr)),
            "test_std": float(np.std(xte)),
            "train_min": float(np.min(xtr)),
            "train_q01": float(np.quantile(xtr, 0.01)),
            "train_q50": float(np.quantile(xtr, 0.50)),
            "train_q99": float(np.quantile(xtr, 0.99)),
            "train_max": float(np.max(xtr)),
            "train_nunique": int(pd.Series(xtr).nunique(dropna=False)),
            "train_top_value": top_val,
            "train_top_freq": top_freq,
            "zero_rate_train": float(np.mean(xtr == 0)),
            "mean_y0": float(np.mean(x0)) if len(x0) else np.nan,
            "mean_y1": float(np.mean(x1)) if len(x1) else np.nan,
            "mean_diff_y1_minus_y0": float(np.mean(x1) - np.mean(x0)) if len(x0) and len(x1) else np.nan,
            "abs_mean_diff_y": abs(float(np.mean(x1) - np.mean(x0))) if len(x0) and len(x1) else np.nan,
            "corr_with_label": corr,
            "abs_corr_with_label": abs(corr) if np.isfinite(corr) else np.nan,
            "single_feature_auc": label_auc,
            "single_feature_auc_abs": label_auc_abs,
            "mutual_info_label": float(mi_map.get(c, np.nan)),
            "train_test_auc": domain_auc,
            "train_test_auc_abs": domain_auc_abs,
            "train_test_ks": ks_train_test,
            "train_test_smd": smd,
            "flags": "|".join(flags),
        })

    meta_profile = pd.DataFrame(rows)
    meta_profile.to_csv(out_dir / "metadata_feature_profile.csv", index=False)

    meta_profile.sort_values("single_feature_auc_abs", ascending=False).to_csv(
        out_dir / "metadata_sorted_by_label_auc.csv", index=False
    )
    meta_profile.sort_values("mutual_info_label", ascending=False).to_csv(
        out_dir / "metadata_sorted_by_mutual_info.csv", index=False
    )
    meta_profile.sort_values("train_test_auc_abs", ascending=False).to_csv(
        out_dir / "metadata_sorted_by_train_test_shift_auc.csv", index=False
    )
    meta_profile[meta_profile["flags"].str.contains("suspicious", na=False)].to_csv(
        out_dir / "metadata_suspicious_label_plus_shift.csv", index=False
    )

    family_summary = (
        meta_profile
        .groupby("family")
        .agg(
            n_features=("feature", "count"),
            mean_label_auc_abs=("single_feature_auc_abs", "mean"),
            max_label_auc_abs=("single_feature_auc_abs", "max"),
            mean_mi=("mutual_info_label", "mean"),
            max_mi=("mutual_info_label", "max"),
            mean_train_test_auc_abs=("train_test_auc_abs", "mean"),
            max_train_test_auc_abs=("train_test_auc_abs", "max"),
            max_train_test_ks=("train_test_ks", "max"),
            n_quasi_constant=("flags", lambda s: int(s.str.contains("quasi_constant").sum())),
            n_high_label_auc=("flags", lambda s: int(s.str.contains("high_label_auc").sum())),
            n_shift=("flags", lambda s: int(s.str.contains("train_test_shift").sum())),
            n_suspicious=("flags", lambda s: int(s.str.contains("suspicious").sum())),
        )
        .reset_index()
        .sort_values(["max_label_auc_abs", "max_train_test_auc_abs"], ascending=False)
    )
    family_summary.to_csv(out_dir / "metadata_family_summary.csv", index=False)

    mode_cv = compute_cv_scores_by_mode(train_feat, test_feat, y, selected_by_mode)
    mode_cv.to_csv(out_dir / "metadata_mode_cv_scores.csv", index=False)

    family_cv = compute_cv_scores_by_family(train_feat, y, meta_profile)
    family_cv.to_csv(out_dir / "metadata_family_cv_scores.csv", index=False)

    train_test_disc = compute_train_test_discriminator(train_feat, test_feat, selected_by_mode)
    train_test_disc.to_csv(out_dir / "metadata_train_test_discriminator_cv.csv", index=False)

    return {
        "train_feat": train_feat,
        "test_feat": test_feat,
        "selected_by_mode": selected_by_mode,
        "meta_profile": meta_profile,
        "family_summary": family_summary,
        "mode_cv": mode_cv,
        "family_cv": family_cv,
        "train_test_disc": train_test_disc,
    }


def cv_score_table(X, y, scoring):
    if X.shape[1] == 0:
        return np.nan, np.nan
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42,
        ),
    )
    scores = cross_val_score(clf, X, y, cv=cv, scoring=scoring)
    return float(scores.mean()), float(scores.std())


def compute_cv_scores_by_mode(train_feat, test_feat, y, selected_by_mode):
    rows = []
    for mode, cols in selected_by_mode.items():
        if len(cols) == 0:
            rows.append({
                "mode": mode,
                "n_features": 0,
                "cv_accuracy_mean": np.nan,
                "cv_accuracy_std": np.nan,
                "cv_balanced_accuracy_mean": np.nan,
                "cv_balanced_accuracy_std": np.nan,
            })
            continue

        X = train_feat[cols].values
        acc_m, acc_s = cv_score_table(X, y, "accuracy")
        bal_m, bal_s = cv_score_table(X, y, "balanced_accuracy")
        rows.append({
            "mode": mode,
            "n_features": len(cols),
            "cv_accuracy_mean": acc_m,
            "cv_accuracy_std": acc_s,
            "cv_balanced_accuracy_mean": bal_m,
            "cv_balanced_accuracy_std": bal_s,
        })

    return pd.DataFrame(rows).sort_values("cv_accuracy_mean", ascending=False)


def compute_cv_scores_by_family(train_feat, y, meta_profile):
    rows = []
    for fam, g in meta_profile.groupby("family"):
        cols = g["feature"].tolist()
        if len(cols) == 0:
            continue
        X = train_feat[cols].values
        acc_m, acc_s = cv_score_table(X, y, "accuracy")
        bal_m, bal_s = cv_score_table(X, y, "balanced_accuracy")
        rows.append({
            "family": fam,
            "n_features": len(cols),
            "cv_accuracy_mean": acc_m,
            "cv_accuracy_std": acc_s,
            "cv_balanced_accuracy_mean": bal_m,
            "cv_balanced_accuracy_std": bal_s,
        })

    return pd.DataFrame(rows).sort_values("cv_accuracy_mean", ascending=False)


def compute_train_test_discriminator(train_feat, test_feat, selected_by_mode):
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for mode, cols in selected_by_mode.items():
        if len(cols) == 0:
            rows.append({
                "mode": mode,
                "n_features": 0,
                "cv_train_vs_test_auc_mean": np.nan,
                "cv_train_vs_test_auc_std": np.nan,
            })
            continue

        X = pd.concat([train_feat[cols], test_feat[cols]], axis=0).values
        d = np.concatenate([np.zeros(len(train_feat)), np.ones(len(test_feat))]).astype(int)

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, solver="liblinear", random_state=42),
        )
        try:
            scores = cross_val_score(clf, X, d, cv=cv, scoring="roc_auc")
            rows.append({
                "mode": mode,
                "n_features": len(cols),
                "cv_train_vs_test_auc_mean": float(scores.mean()),
                "cv_train_vs_test_auc_std": float(scores.std()),
            })
        except Exception as e:
            rows.append({
                "mode": mode,
                "n_features": len(cols),
                "cv_train_vs_test_auc_mean": np.nan,
                "cv_train_vs_test_auc_std": np.nan,
                "error": repr(e),
            })

    return pd.DataFrame(rows).sort_values("cv_train_vs_test_auc_mean", ascending=False)


def md_table(df, n=20):
    if df is None or len(df) == 0:
        return "_Aucune ligne._\n"
    try:
        return df.head(n).to_markdown(index=False) + "\n"
    except Exception:
        return "```csv\n" + df.head(n).to_csv(index=False) + "```\n"


def write_report(out_dir, X_train, y, X_test, raw_profile, cat_reports, meta_results):
    meta_profile = meta_results["meta_profile"]
    family_summary = meta_results["family_summary"]
    mode_cv = meta_results["mode_cv"]
    family_cv = meta_results["family_cv"]
    train_test_disc = meta_results["train_test_disc"]
    selected_by_mode = meta_results["selected_by_mode"]

    label_counts = pd.Series(y).value_counts().sort_index()

    report = []
    report.append("# Feature / metadata EDA report\n")
    report.append("## Dataset\n")
    report.append(f"- Train rows: `{len(X_train)}`\n")
    report.append(f"- Test/Kaggle rows: `{len(X_test)}`\n")
    report.append(f"- Train columns: `{X_train.shape[1]}`\n")
    report.append(f"- Test columns: `{X_test.shape[1]}`\n")
    report.append(f"- Label mean P(y=1): `{np.mean(y):.4f}`\n")
    report.append(f"- Label counts: `{dict(label_counts)}`\n\n")

    report.append("## Metadata modes\n")
    mode_counts = pd.DataFrame([
        {"mode": k, "n_columns": len(v)}
        for k, v in selected_by_mode.items()
    ]).sort_values("n_columns", ascending=False)
    report.append(md_table(mode_counts, 20))

    report.append("\n## Raw columns: highest missing rates\n")
    report.append(md_table(raw_profile.sort_values("train_missing_rate", ascending=False)[
        ["column", "train_missing_rate", "test_missing_rate", "train_nunique_dropna", "train_top_value", "train_top_freq"]
    ], 25))

    report.append("\n## Raw columns: strongest presence/absence label signal\n")
    report.append(md_table(raw_profile.sort_values("abs_label_delta_presence", ascending=False)[
        ["column", "train_present_rate_nonempty", "test_present_rate_nonempty", "label_rate_if_present", "label_rate_if_absent", "label_delta_present_minus_absent"]
    ], 25))

    report.append("\n## Raw columns: strongest train/test presence shift\n")
    report.append(md_table(raw_profile.sort_values("present_rate_shift_abs", ascending=False)[
        ["column", "train_present_rate_nonempty", "test_present_rate_nonempty", "present_rate_shift_abs", "train_top_value", "train_top_freq"]
    ], 25))

    report.append("\n## Metadata features: strongest single-feature label signal\n")
    report.append(md_table(meta_profile.sort_values("single_feature_auc_abs", ascending=False)[
        ["feature", "family", "single_feature_auc", "single_feature_auc_abs", "mutual_info_label", "corr_with_label", "train_test_auc_abs", "flags"]
    ], 30))

    report.append("\n## Metadata features: strongest train/test shift\n")
    report.append(md_table(meta_profile.sort_values("train_test_auc_abs", ascending=False)[
        ["feature", "family", "train_test_auc", "train_test_auc_abs", "train_test_ks", "train_test_smd", "single_feature_auc_abs", "flags"]
    ], 30))

    suspicious = meta_profile[meta_profile["flags"].str.contains("suspicious", na=False)]
    report.append("\n## Potentially suspicious features: label signal + train/test shift\n")
    report.append(md_table(suspicious[
        ["feature", "family", "single_feature_auc_abs", "train_test_auc_abs", "train_test_ks", "train_test_smd", "flags"]
    ].sort_values(["single_feature_auc_abs", "train_test_auc_abs"], ascending=False), 30))

    report.append("\n## Metadata family summary\n")
    report.append(md_table(family_summary, 30))

    report.append("\n## Metadata-only CV by mode\n")
    report.append(md_table(mode_cv, 20))

    report.append("\n## Metadata-only CV by family\n")
    report.append(md_table(family_cv, 30))

    report.append("\n## Train-vs-test discriminator using metadata\n")
    report.append(
        "AUC proche de 0.5 = train/test similaires sur ces metadata. "
        "AUC élevé = distribution shift potentiel.\n\n"
    )
    report.append(md_table(train_test_disc, 20))

    for col, df in cat_reports.items():
        report.append(f"\n## Categorical distribution: `{col}`\n")
        report.append(md_table(df, 30))

    report.append("\n## Files generated\n")
    report.append("- `raw_column_profile.csv`\n")
    report.append("- `raw_top_missing_columns.csv`\n")
    report.append("- `raw_top_train_test_presence_shift.csv`\n")
    report.append("- `raw_top_presence_label_signal.csv`\n")
    report.append("- `metadata_feature_profile.csv`\n")
    report.append("- `metadata_sorted_by_label_auc.csv`\n")
    report.append("- `metadata_sorted_by_mutual_info.csv`\n")
    report.append("- `metadata_sorted_by_train_test_shift_auc.csv`\n")
    report.append("- `metadata_suspicious_label_plus_shift.csv`\n")
    report.append("- `metadata_family_summary.csv`\n")
    report.append("- `metadata_mode_cv_scores.csv`\n")
    report.append("- `metadata_family_cv_scores.csv`\n")
    report.append("- `metadata_train_test_discriminator_cv.csv`\n")
    report.append("- `metadata_columns_by_mode.json`\n")
    report.append("- `categorical_*.csv`\n")

    (out_dir / "report.md").write_text("".join(report), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--x-train", type=str, default=None)
    p.add_argument("--y-train", type=str, default=None)
    p.add_argument("--x-test", type=str, default=None)
    p.add_argument("--out", type=str, default="feature_eda")
    p.add_argument("--zip", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = ensure_dir(args.out)

    X_train, y, X_test, label_col = load_data(args)

    print("[info] X_train:", X_train.shape)
    print("[info] X_test :", X_test.shape)
    print("[info] label column:", label_col)
    print("[info] label mean:", float(np.mean(y)))

    raw_profile = profile_raw_columns(X_train, y, X_test, out_dir)
    cat_reports = make_categorical_reports(X_train, y, X_test, out_dir)
    meta_results = profile_metadata_features(X_train, y, X_test, out_dir)

    write_report(out_dir, X_train, y, X_test, raw_profile, cat_reports, meta_results)

    if args.zip:
        zip_path = shutil.make_archive(str(out_dir), "zip", root_dir=out_dir.parent, base_dir=out_dir.name)
        print("[zip]", zip_path)

    print("[done] report:", out_dir / "report.md")
    print("[done] send me either the zip or at least report.md + the CSVs sorted by label/shift.")


if __name__ == "__main__":
    main()