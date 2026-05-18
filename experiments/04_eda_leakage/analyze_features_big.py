#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import ast
import html
import json
import math
import re
import shutil
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

try:
    from scipy.stats import ks_2samp
except Exception:
    ks_2samp = None

warnings.filterwarnings("ignore")


EMPTY_STRINGS = {"", "nan", "none", "null", "[]", "{}", "na", "n/a"}


# ============================================================
# Utils
# ============================================================

def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def safe_name(x: str, max_len: int = 120) -> str:
    x = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(x))
    return x[:max_len]


def short(x, n: int = 140) -> str:
    s = str(x).replace("\n", "\\n").replace("\r", "\\r")
    return s[:n] + ("..." if len(s) > n else "")


def find_label_column(y_df: pd.DataFrame) -> str:
    candidates = [
        "label", "Label", "target", "Target", "y", "Y",
        "class", "Class", "prediction", "Prediction",
    ]
    for c in candidates:
        if c in y_df.columns:
            return c
    return y_df.columns[-1]


def nonempty_mask(s: pd.Series) -> pd.Series:
    ss = s.astype("object")
    st = ss.astype(str).str.strip().str.lower()
    return ss.notna() & ~st.isin(EMPTY_STRINGS)

def to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("float64")


def bool_like_to_float(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.lower()
        .str.strip()
        .map({
            "true": 1.0,
            "false": 0.0,
            "1": 1.0,
            "0": 0.0,
            "yes": 1.0,
            "no": 0.0,
        })
    )


def safe_auc(y, x):
    y = np.asarray(y).astype(int)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 5:
        return np.nan, np.nan
    if len(np.unique(y[ok])) < 2 or len(np.unique(x[ok])) < 2:
        return np.nan, np.nan
    try:
        auc = float(roc_auc_score(y[ok], x[ok]))
        return auc, max(auc, 1.0 - auc)
    except Exception:
        return np.nan, np.nan


def safe_corr(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 5:
        return np.nan
    if np.std(y[ok]) <= 1e-12 or np.std(x[ok]) <= 1e-12:
        return np.nan
    try:
        return float(np.corrcoef(y[ok], x[ok])[0, 1])
    except Exception:
        return np.nan


def safe_ks(x1, x2):
    if ks_2samp is None:
        return np.nan
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x2 = x2[np.isfinite(x2)]
    if len(x1) < 5 or len(x2) < 5:
        return np.nan
    try:
        return float(ks_2samp(x1, x2).statistic)
    except Exception:
        return np.nan


def standardized_mean_diff(x1, x2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    x1 = x1[np.isfinite(x1)]
    x2 = x2[np.isfinite(x2)]
    if len(x1) < 5 or len(x2) < 5:
        return np.nan
    denom = math.sqrt(0.5 * (np.var(x1) + np.var(x2)))
    if denom <= 1e-12:
        return np.nan
    return float((np.mean(x1) - np.mean(x2)) / denom)


def top_value_and_freq(s: pd.Series):
    vals = s.astype("object").where(s.notna(), "__NA__").astype(str)
    if len(vals) == 0:
        return "", np.nan
    vc = vals.value_counts(dropna=False, normalize=True)
    if len(vc) == 0:
        return "", np.nan
    return short(vc.index[0]), float(vc.iloc[0])


def infer_family(col: str) -> str:
    c = col.lower()

    if c in {"challenge_id"}:
        return "id_leakage"
    if re.search(r"(^|\.)(id|id_str)$", c) or c.endswith("_id") or c.endswith("_id_str"):
        return "id_leakage"
    if "screen_name" in c or c.endswith(".name") or c == "name":
        return "identity_text"
    if "permalink" in c:
        return "permalink"
    if "url" in c:
        return "url"
    if "source" in c:
        return "source"
    if "lang" in c:
        return "lang"
    if "created_at" in c or "timestamp" in c or "time_zone" in c or "utc_offset" in c:
        return "time"
    if c.startswith("user."):
        return "main_user"
    if c.startswith("quoted_status.user."):
        return "quoted_user"
    if c.startswith("quoted_status."):
        return "quoted_status"
    if c.startswith("entities.") or c.startswith("extended_entities.") or "entities." in c:
        return "entities_media"
    if c.startswith("place.") or c.startswith("geo") or c.startswith("coordinates"):
        return "geo_place"
    if c in {"full_text", "text"} or "full_text" in c:
        return "text"
    if "retweet_count" in c or "favorite_count" in c or "quote_count" in c or "reply_count" in c:
        return "tweet_counts"
    if "possibly_sensitive" in c or "truncated" in c or "retweeted" in c or "favorited" in c or "is_quote_status" in c:
        return "tweet_flags"
    return "other"


def leakage_flag(col: str) -> str:
    c = col.lower()
    flags = []

    if c == "challenge_id":
        flags.append("challenge_id_do_not_use")
    if re.search(r"(^|\.)(id|id_str)$", c) or c.endswith("_id") or c.endswith("_id_str"):
        flags.append("id_like_do_not_use_raw")
    if "screen_name" in c:
        flags.append("screen_name_high_leakage")
    if c.endswith(".name") or c == "name":
        flags.append("name_high_leakage")
    if "permalink" in c:
        flags.append("permalink_high_leakage")
    if c.endswith(".url") or c == "url" or "expanded" in c or "display" in c:
        flags.append("exact_url_dangerous")
    if "profile_image_url" in c or "background_image_url" in c:
        flags.append("image_url_dangerous")
    if "profile_link_color" in c or "profile_background_color" in c or "profile_text_color" in c:
        flags.append("profile_color_low_priority")
    return "|".join(flags)


def parse_source_client(x) -> str:
    if pd.isna(x):
        return "MISSING"
    x = html.unescape(str(x))
    m = re.search(r">([^<]+)<", x)
    if m:
        return m.group(1).strip()
    x = re.sub(r"<.*?>", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x if x else "MISSING"


def clean_text_series(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .replace({"nan": "", "None": ""})
        .str.replace(r"https?://\S+|www\.\S+", " URL ", regex=True)
        .str.replace(r"@\w+", " @USER ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def try_len_collection(x):
    if pd.isna(x):
        return 0
    if isinstance(x, (list, tuple, dict)):
        return len(x)
    s = str(x).strip()
    if s.lower() in EMPTY_STRINGS:
        return 0

    # JSON/Python-list-like cases.
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, dict):
                return len(obj)
            if isinstance(obj, (list, tuple, set)):
                return len(obj)
        except Exception:
            pass

    # Fallback heuristics: count dict-ish objects or commas.
    if s.startswith("[") and s.endswith("]"):
        n_objs = s.count("{")
        if n_objs > 0:
            return n_objs
        return s.count(",") + 1

    return 1


def parse_date_series(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s, format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
    fallback = pd.to_datetime(s, errors="coerce", utc=True)
    return dt.fillna(fallback)


# ============================================================
# Load
# ============================================================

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

    if "challenge_id" in X_train.columns and "challenge_id" in y_df.columns:
        tmp = X_train[["challenge_id"]].merge(
            y_df[["challenge_id", label_col]],
            on="challenge_id",
            how="left",
        )
        if tmp[label_col].isna().any():
            raise ValueError("Some labels are missing after challenge_id merge.")
        y = tmp[label_col].astype(int).values
    else:
        y = y_df[label_col].astype(int).values

    if len(y) != len(X_train):
        raise ValueError(f"len(y)={len(y)} != len(X_train)={len(X_train)}")

    return X_train, y, X_test, label_col


# ============================================================
# Raw column profiling
# ============================================================

def profile_raw_columns(X_train, y, X_test, out_dir):
    rows = []
    all_cols = sorted(set(X_train.columns) | set(X_test.columns))

    for col in all_cols:
        tr = X_train[col] if col in X_train.columns else pd.Series([np.nan] * len(X_train))
        te = X_test[col] if col in X_test.columns else pd.Series([np.nan] * len(X_test))

        tr_present = nonempty_mask(tr)
        te_present = nonempty_mask(te)

        tr_top, tr_top_freq = top_value_and_freq(tr)
        te_top, te_top_freq = top_value_and_freq(te)

        num_tr = to_numeric(tr).astype("float64")
        num_te = to_numeric(te).astype("float64")
        bool_tr = bool_like_to_float(tr)
        bool_te = bool_like_to_float(te)

        numeric_parse_rate = float(num_tr.notna().mean())
        bool_parse_rate = float(bool_tr.notna().mean())

        # Presence label signal.
        label_present = np.nan
        label_absent = np.nan
        label_delta = np.nan
        presence_auc = np.nan
        presence_auc_abs = np.nan
        if tr_present.nunique() > 1:
            label_present = float(np.mean(y[tr_present.values])) if tr_present.sum() else np.nan
            label_absent = float(np.mean(y[(~tr_present).values])) if (~tr_present).sum() else np.nan
            if np.isfinite(label_present) and np.isfinite(label_absent):
                label_delta = label_present - label_absent
            presence_auc, presence_auc_abs = safe_auc(y, tr_present.astype(float).values)

        # Numeric label signal.
        numeric_auc, numeric_auc_abs = safe_auc(y, num_tr.fillna(num_tr.median()).values)
        numeric_corr = safe_corr(y, num_tr.fillna(num_tr.median()).values)

        # Bool label signal.
        bool_auc, bool_auc_abs = safe_auc(y, bool_tr.fillna(0).values)

        # Train/test shift.
        present_shift = abs(float(tr_present.mean()) - float(te_present.mean()))
        numeric_domain_auc, numeric_domain_auc_abs = safe_auc(
            np.concatenate([np.zeros(len(num_tr)), np.ones(len(num_te))]),
            np.concatenate([
                num_tr.fillna(num_tr.median()).values,
                num_te.fillna(num_tr.median()).values,
            ]),
        )
        numeric_ks = safe_ks(num_tr.values, num_te.values)
        numeric_smd = standardized_mean_diff(num_tr.values, num_te.values)

        rows.append({
            "column": col,
            "family": infer_family(col),
            "leakage_flags": leakage_flag(col),
            "in_train": col in X_train.columns,
            "in_test": col in X_test.columns,
            "train_dtype": str(tr.dtype),
            "test_dtype": str(te.dtype),
            "train_missing_rate": float(tr.isna().mean()),
            "test_missing_rate": float(te.isna().mean()),
            "train_present_rate_nonempty": float(tr_present.mean()),
            "test_present_rate_nonempty": float(te_present.mean()),
            "present_rate_shift_abs": present_shift,
            "train_nunique_dropna": int(tr.nunique(dropna=True)),
            "test_nunique_dropna": int(te.nunique(dropna=True)),
            "train_top_value": tr_top,
            "train_top_freq": tr_top_freq,
            "test_top_value": te_top,
            "test_top_freq": te_top_freq,
            "train_constant_exact": int(tr.nunique(dropna=False) <= 1),
            "train_quasi_constant_990": int(tr_top_freq >= 0.990 if np.isfinite(tr_top_freq) else 0),
            "train_quasi_constant_995": int(tr_top_freq >= 0.995 if np.isfinite(tr_top_freq) else 0),
            "numeric_parse_rate_train": numeric_parse_rate,
            "bool_parse_rate_train": bool_parse_rate,
            "numeric_mean_train": float(num_tr.mean()) if num_tr.notna().any() else np.nan,
            "numeric_mean_test": float(num_te.mean()) if num_te.notna().any() else np.nan,
            "numeric_std_train": float(num_tr.std()) if num_tr.notna().any() else np.nan,
            "numeric_min_train": float(num_tr.min()) if num_tr.notna().any() else np.nan,
            "numeric_q50_train": float(num_tr.quantile(0.50)) if num_tr.notna().any() else np.nan,
            "numeric_q99_train": float(num_tr.quantile(0.99)) if num_tr.notna().any() else np.nan,
            "numeric_max_train": float(num_tr.max()) if num_tr.notna().any() else np.nan,
            "label_rate_if_present": label_present,
            "label_rate_if_absent": label_absent,
            "label_delta_present_minus_absent": label_delta,
            "abs_label_delta_presence": abs(label_delta) if np.isfinite(label_delta) else np.nan,
            "presence_auc_abs": presence_auc_abs,
            "numeric_auc": numeric_auc,
            "numeric_auc_abs": numeric_auc_abs,
            "numeric_corr_with_label": numeric_corr,
            "abs_numeric_corr_with_label": abs(numeric_corr) if np.isfinite(numeric_corr) else np.nan,
            "bool_auc_abs": bool_auc_abs,
            "numeric_train_test_auc_abs": numeric_domain_auc_abs,
            "numeric_train_test_ks": numeric_ks,
            "numeric_train_test_smd": numeric_smd,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "raw_column_profile_all.csv", index=False)

    # Useful sorted views.
    df.sort_values("abs_label_delta_presence", ascending=False).to_csv(
        out_dir / "raw_sorted_by_presence_label_signal.csv", index=False
    )
    df.sort_values("numeric_auc_abs", ascending=False).to_csv(
        out_dir / "raw_sorted_by_numeric_label_auc.csv", index=False
    )
    df.sort_values("present_rate_shift_abs", ascending=False).to_csv(
        out_dir / "raw_sorted_by_presence_train_test_shift.csv", index=False
    )
    df.sort_values("numeric_train_test_auc_abs", ascending=False).to_csv(
        out_dir / "raw_sorted_by_numeric_train_test_shift.csv", index=False
    )
    df[df["train_quasi_constant_995"] == 1].to_csv(
        out_dir / "raw_quasi_constant_995.csv", index=False
    )
    df[df["leakage_flags"].astype(str).str.len() > 0].to_csv(
        out_dir / "raw_leakage_or_dangerous_columns.csv", index=False
    )

    return df


# ============================================================
# Categorical analysis
# ============================================================

def categorical_stats_for_column(X_train, y, X_test, col, out_dir, top_k=100):
    if col == "__source_client__":
        if "source" not in X_train.columns:
            return None
        tr = X_train["source"].map(parse_source_client)
        te = X_test["source"].map(parse_source_client) if "source" in X_test.columns else pd.Series(["MISSING"] * len(X_test))
    else:
        if col not in X_train.columns:
            return None
        tr = X_train[col]
        te = X_test[col] if col in X_test.columns else pd.Series([np.nan] * len(X_test))

    trv = tr.astype("object").where(nonempty_mask(tr), "MISSING").astype(str)
    tev = te.astype("object").where(nonempty_mask(te), "MISSING").astype(str)

    train_counts = trv.value_counts(dropna=False)
    test_counts = tev.value_counts(dropna=False)

    label_df = pd.DataFrame({"value": trv, "y": y})
    label_agg = label_df.groupby("value")["y"].agg(["mean", "count"])

    values = sorted(
        set(train_counts.index) | set(test_counts.index),
        key=lambda v: train_counts.get(v, 0) + test_counts.get(v, 0),
        reverse=True,
    )

    rows = []
    for v in values[:top_k]:
        tr_count = int(train_counts.get(v, 0))
        te_count = int(test_counts.get(v, 0))
        tr_rate = tr_count / len(X_train)
        te_rate = te_count / len(X_test)

        rows.append({
            "column": col,
            "value": short(v),
            "train_count": tr_count,
            "train_rate": tr_rate,
            "test_count": te_count,
            "test_rate": te_rate,
            "train_test_rate_diff": tr_rate - te_rate,
            "abs_train_test_rate_diff": abs(tr_rate - te_rate),
            "label_mean_train": float(label_agg.loc[v, "mean"]) if v in label_agg.index else np.nan,
            "label_count_train": int(label_agg.loc[v, "count"]) if v in label_agg.index else 0,
            "label_lift_vs_global": (
                float(label_agg.loc[v, "mean"] - np.mean(y))
                if v in label_agg.index else np.nan
            ),
        })

    out = pd.DataFrame(rows)
    out_path = out_dir / "categorical" / f"categorical_{safe_name(col)}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    # Summary scores for the column.
    p = train_counts / len(X_train)
    q = test_counts / len(X_test)
    all_vals = sorted(set(p.index) | set(q.index))
    p_arr = np.array([p.get(v, 0.0) for v in all_vals])
    q_arr = np.array([q.get(v, 0.0) for v in all_vals])
    tv = 0.5 * np.abs(p_arr - q_arr).sum()

    # Entropy.
    p_nonzero = p_arr[p_arr > 0]
    entropy = -float(np.sum(p_nonzero * np.log2(p_nonzero))) if len(p_nonzero) else np.nan

    # Weighted label spread.
    tmp = out.copy()
    tmp = tmp[tmp["label_count_train"] >= 20]
    if len(tmp):
        max_lift = float(tmp["label_lift_vs_global"].abs().max())
    else:
        max_lift = np.nan

    return {
        "column": col,
        "nunique_train": int(trv.nunique()),
        "nunique_test": int(tev.nunique()),
        "entropy_train": entropy,
        "total_variation_train_test": float(tv),
        "max_abs_label_lift_top_values_min20": max_lift,
        "top_train_value": short(train_counts.index[0]) if len(train_counts) else "",
        "top_train_freq": float(train_counts.iloc[0] / len(X_train)) if len(train_counts) else np.nan,
        "file": str(out_path),
    }


def run_categorical_analysis(X_train, y, X_test, raw_profile, out_dir, max_cols=80):
    candidates = []

    # Hand-picked potentially useful categoricals.
    hand = [
        "__source_client__",
        "source",
        "lang",
        "user.lang",
        "user.time_zone",
        "user.utc_offset",
        "user.translator_type",
        "user.verified",
        "user.default_profile",
        "user.default_profile_image",
        "user.geo_enabled",
        "user.protected",
        "user.is_translator",
        "filter_level",
        "place.country_code",
        "place.country",
        "place.place_type",
        "possibly_sensitive",
        "truncated",
        "is_quote_status",
        "quoted_status.source",
        "quoted_status.lang",
        "quoted_status.user.lang",
        "quoted_status.user.verified",
        "quoted_status.user.default_profile",
        "quoted_status.user.default_profile_image",
        "quoted_status.user.geo_enabled",
        "quoted_status.user.translator_type",
        "quoted_status.place.country_code",
        "quoted_status.place.place_type",
    ]
    for c in hand:
        if c == "__source_client__" or c in X_train.columns:
            candidates.append(c)

    # Add low/medium cardinality object columns.
    rp = raw_profile.copy()
    low_cat = rp[
        (rp["train_nunique_dropna"] >= 2)
        & (rp["train_nunique_dropna"] <= 200)
        & (rp["family"] != "id_leakage")
    ].sort_values(["abs_label_delta_presence", "present_rate_shift_abs"], ascending=False)

    for c in low_cat["column"].tolist():
        if c in X_train.columns and c not in candidates:
            candidates.append(c)
        if len(candidates) >= max_cols:
            break

    summaries = []
    for c in candidates:
        res = categorical_stats_for_column(X_train, y, X_test, c, out_dir)
        if res is not None:
            summaries.append(res)

    summary = pd.DataFrame(summaries)
    if len(summary):
        summary.sort_values(
            ["max_abs_label_lift_top_values_min20", "total_variation_train_test"],
            ascending=False,
        ).to_csv(out_dir / "categorical_summary.csv", index=False)
    else:
        summary.to_csv(out_dir / "categorical_summary.csv", index=False)

    return summary


# ============================================================
# Candidate engineered features
# ============================================================

def add_feature(feats, name, values, family, source_cols, comment=""):
    s = pd.Series(values)
    feats[name] = {
        "values": s,
        "family": family,
        "source_cols": "|".join(source_cols) if isinstance(source_cols, (list, tuple)) else str(source_cols),
        "comment": comment,
    }


def make_text_stats(prefix, s, feats, source_col):
    txt = clean_text_series(s)
    add_feature(feats, f"{prefix}__len", txt.str.len(), "text_stats", [source_col])
    add_feature(feats, f"{prefix}__word_count", txt.str.split().str.len().fillna(0), "text_stats", [source_col])
    add_feature(feats, f"{prefix}__url_count", txt.str.count(r"\bURL\b|https?://"), "text_stats", [source_col])
    add_feature(feats, f"{prefix}__mention_count", txt.str.count(r"@USER|@\w+"), "text_stats", [source_col])
    add_feature(feats, f"{prefix}__hashtag_count", txt.str.count(r"#\w+"), "text_stats", [source_col])
    add_feature(feats, f"{prefix}__exclamation_count", txt.str.count(r"!"), "text_stats", [source_col])
    add_feature(feats, f"{prefix}__question_count", txt.str.count(r"\?"), "text_stats", [source_col])
    add_feature(feats, f"{prefix}__uppercase_count", txt.str.count(r"[A-ZÀ-Ý]"), "text_stats", [source_col])
    add_feature(
        feats,
        f"{prefix}__uppercase_ratio",
        txt.str.count(r"[A-ZÀ-Ý]") / txt.str.len().replace(0, np.nan),
        "text_stats",
        [source_col],
    )
    add_feature(
        feats,
        f"{prefix}__digit_count",
        txt.str.count(r"\d"),
        "text_stats",
        [source_col],
    )
    add_feature(
        feats,
        f"{prefix}__emoji_like_count",
        txt.str.count(r"[^\w\s,.!?;:'\"@#/\-()À-ÿ]"),
        "text_stats",
        [source_col],
    )


def build_engineered_features(X_train, X_test, raw_profile, out_dir):
    all_df = pd.concat(
        [
            X_train.assign(__split__="train"),
            X_test.assign(__split__="test"),
        ],
        axis=0,
        ignore_index=True,
    )

    feats = {}

    # Presence for every raw column.
    for col in all_df.columns:
        if col == "__split__":
            continue
        add_feature(
            feats,
            f"has__{col}",
            nonempty_mask(all_df[col]).astype(float),
            "presence_all_columns",
            [col],
            "presence/non-empty indicator for raw column",
        )

    # Numeric/log features for numeric-ish columns.
    for col in all_df.columns:
        if col == "__split__":
            continue

        num = to_numeric(all_df[col])
        parse_rate = float(num.notna().mean())
        if parse_rate >= 0.50 and num.nunique(dropna=True) >= 2:
            add_feature(
                feats,
                f"num__{col}",
                num,
                "numeric_raw",
                [col],
                "raw numeric parsed value",
            )

            if num.dropna().min() >= 0:
                add_feature(
                    feats,
                    f"log1p__{col}",
                    np.log1p(num.clip(lower=0)),
                    "numeric_log1p",
                    [col],
                    "log1p of non-negative numeric value",
                )

    # Bool-like columns.
    for col in all_df.columns:
        if col == "__split__":
            continue

        b = bool_like_to_float(all_df[col])
        if b.notna().mean() >= 0.50 and b.nunique(dropna=True) >= 2:
            add_feature(
                feats,
                f"bool__{col}",
                b,
                "bool_raw",
                [col],
                "boolean-like feature",
            )

    # Collection counts for entity/list columns.
    collection_keywords = [
        "entities", "extended_entities", "media", "hashtags", "urls",
        "user_mentions", "symbols", "withheld_in_countries",
        "display_text_range", "bounding_box.coordinates",
    ]
    for col in all_df.columns:
        if col == "__split__":
            continue
        if any(k in col for k in collection_keywords):
            vals = all_df[col].map(try_len_collection)
            if vals.nunique(dropna=True) >= 2:
                add_feature(
                    feats,
                    f"count_items__{col}",
                    vals,
                    "collection_counts",
                    [col],
                    "heuristic item count for list/json-like column",
                )

    # Parsed source client and source one-hot top categories.
    if "source" in all_df.columns:
        src = all_df["source"].map(parse_source_client).fillna("MISSING").astype(str)
        vc_train = src[all_df["__split__"].eq("train")].value_counts(normalize=True)
        add_feature(
            feats,
            "source_client_freq_train",
            src.map(vc_train).fillna(0.0),
            "source",
            ["source"],
            "frequency encoding of parsed source client using train frequencies",
        )

        top_sources = vc_train.head(40).index.tolist()
        for val in top_sources:
            add_feature(
                feats,
                f"source_client_is__{safe_name(val, 60)}",
                (src == val).astype(float),
                "source_onehot",
                ["source"],
                f"top source one-hot: {val}",
            )

    # Quoted source separately.
    if "quoted_status.source" in all_df.columns:
        qsrc = all_df["quoted_status.source"].map(parse_source_client).fillna("MISSING").astype(str)
        vc_train = qsrc[all_df["__split__"].eq("train")].value_counts(normalize=True)
        add_feature(
            feats,
            "quoted_source_client_freq_train",
            qsrc.map(vc_train).fillna(0.0),
            "quoted_source",
            ["quoted_status.source"],
            "frequency encoding of quoted source client",
        )
        for val in vc_train.head(20).index.tolist():
            add_feature(
                feats,
                f"quoted_source_client_is__{safe_name(val, 60)}",
                (qsrc == val).astype(float),
                "quoted_source_onehot",
                ["quoted_status.source"],
                f"top quoted source one-hot: {val}",
            )

    # Text features.
    text_candidates = [
        ("main_full_text", "full_text"),
        ("main_text", "text"),
        ("extended_full_text", "extended_tweet.full_text"),
        ("bio", "user.description"),
        ("location", "user.location"),
        ("quoted_text", "quoted_status.text"),
        ("quoted_full_text", "quoted_status.extended_tweet.full_text"),
        ("quoted_bio", "quoted_status.user.description"),
        ("quoted_location", "quoted_status.user.location"),
    ]
    for prefix, col in text_candidates:
        if col in all_df.columns:
            make_text_stats(prefix, all_df[col], feats, col)

    # Date/time features.
    date_cols = ["created_at", "user.created_at", "quoted_status.created_at", "quoted_status.user.created_at"]
    parsed_dates = {}
    for col in date_cols:
        if col in all_df.columns:
            dt = parse_date_series(all_df[col])
            parsed_dates[col] = dt
            if dt.notna().mean() > 0.01:
                add_feature(feats, f"date__{col}__hour", dt.dt.hour, "time", [col])
                add_feature(feats, f"date__{col}__dayofweek", dt.dt.dayofweek, "time", [col])
                add_feature(feats, f"date__{col}__month", dt.dt.month, "time", [col])
                add_feature(feats, f"date__{col}__year", dt.dt.year, "time", [col])

    if "created_at" in parsed_dates and "user.created_at" in parsed_dates:
        age_days = (
            parsed_dates["created_at"] - parsed_dates["user.created_at"]
        ).dt.total_seconds() / (3600 * 24)
        age_days = age_days.where(age_days >= 0, np.nan)
        add_feature(feats, "derived__account_age_days", age_days, "derived_user", ["created_at", "user.created_at"])
        add_feature(feats, "derived__log1p_account_age_days", np.log1p(age_days.fillna(0)), "derived_user", ["created_at", "user.created_at"])

    if "quoted_status.created_at" in parsed_dates and "quoted_status.user.created_at" in parsed_dates:
        q_age_days = (
            parsed_dates["quoted_status.created_at"] - parsed_dates["quoted_status.user.created_at"]
        ).dt.total_seconds() / (3600 * 24)
        q_age_days = q_age_days.where(q_age_days >= 0, np.nan)
        add_feature(feats, "derived__quoted_account_age_days", q_age_days, "derived_quoted", ["quoted_status.created_at", "quoted_status.user.created_at"])
        add_feature(feats, "derived__log1p_quoted_account_age_days", np.log1p(q_age_days.fillna(0)), "derived_quoted", ["quoted_status.created_at", "quoted_status.user.created_at"])

    # Timestamp ms.
    if "timestamp_ms" in all_df.columns:
        ts = to_numeric(all_df["timestamp_ms"])
        dt = pd.to_datetime(ts, unit="ms", errors="coerce", utc=True)
        if dt.notna().mean() > 0.01:
            add_feature(feats, "timestamp_ms__hour", dt.dt.hour, "time", ["timestamp_ms"])
            add_feature(feats, "timestamp_ms__dayofweek", dt.dt.dayofweek, "time", ["timestamp_ms"])

    # Ratios for columns that exist.
    def add_ratio(name, numerator_col, denominator_col, family):
        if numerator_col in all_df.columns and denominator_col in all_df.columns:
            a = to_numeric(all_df[numerator_col])
            b = to_numeric(all_df[denominator_col])
            r = a / b.replace(0, np.nan)
            if r.notna().mean() > 0.01 and r.nunique(dropna=True) >= 2:
                add_feature(
                    feats,
                    name,
                    r.replace([np.inf, -np.inf], np.nan),
                    family,
                    [numerator_col, denominator_col],
                    "ratio feature",
                )
                add_feature(
                    feats,
                    "log1p__" + name,
                    np.log1p(r.clip(lower=0).replace([np.inf, -np.inf], np.nan)),
                    family,
                    [numerator_col, denominator_col],
                    "log1p ratio feature",
                )

    # Main user ratios only if columns exist.
    add_ratio("ratio__user_favourites_per_status", "user.favourites_count", "user.statuses_count", "derived_user")
    add_ratio("ratio__user_listed_per_status", "user.listed_count", "user.statuses_count", "derived_user")

    if "derived__account_age_days" in feats:
        age = feats["derived__account_age_days"]["values"]
        for col in ["user.statuses_count", "user.favourites_count", "user.listed_count"]:
            if col in all_df.columns:
                x = to_numeric(all_df[col])
                r = x / age.replace(0, np.nan)
                add_feature(feats, f"ratio__{col}_per_account_day", r, "derived_user", [col, "account_age_days"])

    # Tweet interaction ratios.
    add_ratio("ratio__favorite_per_retweet", "favorite_count", "retweet_count", "derived_tweet_counts")
    add_ratio("ratio__quote_per_retweet", "quote_count", "retweet_count", "derived_tweet_counts")
    add_ratio("ratio__reply_per_retweet", "reply_count", "retweet_count", "derived_tweet_counts")
    add_ratio("ratio__reply_per_favorite", "reply_count", "favorite_count", "derived_tweet_counts")

    # Quoted user/tweet ratios if present.
    add_ratio("ratio__quoted_user_followers_per_friends", "quoted_status.user.followers_count", "quoted_status.user.friends_count", "derived_quoted")
    add_ratio("ratio__quoted_user_listed_per_followers", "quoted_status.user.listed_count", "quoted_status.user.followers_count", "derived_quoted")
    add_ratio("ratio__quoted_user_statuses_per_followers", "quoted_status.user.statuses_count", "quoted_status.user.followers_count", "derived_quoted")
    add_ratio("ratio__quoted_favorite_per_retweet", "quoted_status.favorite_count", "quoted_status.retweet_count", "derived_quoted")

    # Convert to dataframe.
    feat_df = pd.DataFrame({name: d["values"].values for name, d in feats.items()})
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan)

    train_mask = all_df["__split__"].eq("train").values
    test_mask = all_df["__split__"].eq("test").values

    X_feat_train = feat_df.loc[train_mask].reset_index(drop=True)
    X_feat_test = feat_df.loc[test_mask].reset_index(drop=True)

    meta_rows = []
    for name, d in feats.items():
        meta_rows.append({
            "feature": name,
            "family": d["family"],
            "source_cols": d["source_cols"],
            "comment": d["comment"],
        })
    feat_meta = pd.DataFrame(meta_rows)

    feat_meta.to_csv(out_dir / "engineered_feature_definitions.csv", index=False)

    return X_feat_train, X_feat_test, feat_meta


def score_engineered_features(X_train_feat, y, X_test_feat, feat_meta, out_dir):
    rows = []

    # Mutual information can be expensive but useful.
    X_tmp = X_train_feat.copy()
    X_tmp = X_tmp.fillna(0)
    discrete_mask = np.array([
        X_tmp[c].nunique(dropna=False) <= 10
        for c in X_tmp.columns
    ], dtype=bool)

    try:
        mi = mutual_info_classif(
            X_tmp.values,
            y,
            discrete_features=discrete_mask,
            random_state=42,
        )
        mi_map = dict(zip(X_tmp.columns, mi))
    except Exception as e:
        print("[warning] mutual_info failed:", repr(e))
        mi_map = {c: np.nan for c in X_tmp.columns}

    domain_y = np.concatenate([np.zeros(len(X_train_feat)), np.ones(len(X_test_feat))])

    for c in X_train_feat.columns:
        xtr = X_train_feat[c]
        xte = X_test_feat[c]

        top_val, top_freq = top_value_and_freq(xtr)
        auc, auc_abs = safe_auc(y, xtr.fillna(xtr.median()).values)
        corr = safe_corr(y, xtr.fillna(xtr.median()).values)

        domain_auc, domain_auc_abs = safe_auc(
            domain_y,
            np.concatenate([
                xtr.fillna(xtr.median()).values,
                xte.fillna(xtr.median()).values,
            ]),
        )
        ks = safe_ks(xtr.values, xte.values)
        smd = standardized_mean_diff(xtr.values, xte.values)

        y0 = xtr[y == 0]
        y1 = xtr[y == 1]

        rows.append({
            "feature": c,
            "train_missing_rate": float(xtr.isna().mean()),
            "test_missing_rate": float(xte.isna().mean()),
            "train_nunique": int(xtr.nunique(dropna=True)),
            "train_top_value": top_val,
            "train_top_freq": top_freq,
            "train_mean": float(xtr.mean()) if xtr.notna().any() else np.nan,
            "test_mean": float(xte.mean()) if xte.notna().any() else np.nan,
            "train_std": float(xtr.std()) if xtr.notna().any() else np.nan,
            "mean_y0": float(y0.mean()) if y0.notna().any() else np.nan,
            "mean_y1": float(y1.mean()) if y1.notna().any() else np.nan,
            "mean_diff_y1_minus_y0": (
                float(y1.mean() - y0.mean())
                if y0.notna().any() and y1.notna().any() else np.nan
            ),
            "auc": auc,
            "auc_abs": auc_abs,
            "corr_with_label": corr,
            "abs_corr_with_label": abs(corr) if np.isfinite(corr) else np.nan,
            "mutual_info": float(mi_map.get(c, np.nan)),
            "train_test_auc_abs": domain_auc_abs,
            "train_test_ks": ks,
            "train_test_smd": smd,
            "quasi_constant_995": int(top_freq >= 0.995 if np.isfinite(top_freq) else 0),
        })

    prof = pd.DataFrame(rows)
    prof = prof.merge(feat_meta, on="feature", how="left")

    # Flags.
    flags = []
    for _, r in prof.iterrows():
        f = []
        if r["quasi_constant_995"]:
            f.append("quasi_constant")
        if np.isfinite(r["auc_abs"]) and r["auc_abs"] >= 0.60:
            f.append("high_label_auc")
        if np.isfinite(r["mutual_info"]) and r["mutual_info"] >= 0.01:
            f.append("high_mi")
        if np.isfinite(r["train_test_auc_abs"]) and r["train_test_auc_abs"] >= 0.60:
            f.append("train_test_shift_auc")
        if np.isfinite(r["train_test_ks"]) and r["train_test_ks"] >= 0.10:
            f.append("train_test_shift_ks")
        if "high_label_auc" in f and any(x.startswith("train_test_shift") for x in f):
            f.append("suspicious_signal_plus_shift")
        if "id" in str(r["source_cols"]).lower():
            f.append("source_col_id_like_check")
        flags.append("|".join(f))

    prof["flags"] = flags

    prof.to_csv(out_dir / "engineered_feature_profile_all.csv", index=False)
    prof.sort_values("auc_abs", ascending=False).to_csv(
        out_dir / "engineered_sorted_by_label_auc.csv", index=False
    )
    prof.sort_values("mutual_info", ascending=False).to_csv(
        out_dir / "engineered_sorted_by_mutual_info.csv", index=False
    )
    prof.sort_values("train_test_auc_abs", ascending=False).to_csv(
        out_dir / "engineered_sorted_by_train_test_shift.csv", index=False
    )
    prof[prof["flags"].str.contains("suspicious", na=False)].to_csv(
        out_dir / "engineered_suspicious_signal_plus_shift.csv", index=False
    )

    family_summary = (
        prof.groupby("family")
        .agg(
            n_features=("feature", "count"),
            max_auc_abs=("auc_abs", "max"),
            mean_auc_abs=("auc_abs", "mean"),
            max_mi=("mutual_info", "max"),
            mean_mi=("mutual_info", "mean"),
            max_train_test_auc_abs=("train_test_auc_abs", "max"),
            n_high_auc=("flags", lambda s: int(s.str.contains("high_label_auc").sum())),
            n_shift=("flags", lambda s: int(s.str.contains("train_test_shift").sum())),
            n_suspicious=("flags", lambda s: int(s.str.contains("suspicious").sum())),
        )
        .reset_index()
        .sort_values(["max_auc_abs", "max_mi"], ascending=False)
    )
    family_summary.to_csv(out_dir / "engineered_family_summary.csv", index=False)

    return prof, family_summary


# ============================================================
# CV tests on engineered feature groups
# ============================================================

def cv_lr_score(X, y, scoring="accuracy"):
    if X.shape[1] == 0:
        return np.nan, np.nan
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    if X.nunique(dropna=False).sum() <= X.shape[1]:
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
    scores = cross_val_score(clf, X.values, y, cv=cv, scoring=scoring)
    return float(scores.mean()), float(scores.std())


def run_group_cv(X_train_feat, y, prof, out_dir):
    rows = []

    groups = {}

    # Families.
    for fam, g in prof.groupby("family"):
        groups[f"family::{fam}"] = g["feature"].tolist()

    # Top-k by AUC, excluding quasi constants and suspicious shift.
    usable = prof[
        (prof["quasi_constant_995"] == 0)
        & (~prof["flags"].str.contains("suspicious", na=False))
    ].copy()

    for k in [10, 20, 40, 80, 120, 200]:
        groups[f"top_auc_{k}"] = usable.sort_values("auc_abs", ascending=False)["feature"].head(k).tolist()
        groups[f"top_mi_{k}"] = usable.sort_values("mutual_info", ascending=False)["feature"].head(k).tolist()

    # Safe-ish groups.
    danger_patterns = [
        "id_like", "screen_name", "name_high", "permalink", "exact_url",
        "image_url", "challenge_id",
    ]

    def is_dangerous_source(src):
        s = str(src).lower()
        return any(p in s for p in ["id_str", "challenge_id", "screen_name", ".name", "permalink"])

    safe = usable[~usable["source_cols"].map(is_dangerous_source)]
    groups["safe_all_nonconstant"] = safe["feature"].tolist()

    # Reasonable compact candidates.
    compact_families = [
        "numeric_log1p",
        "bool_raw",
        "presence_all_columns",
        "text_stats",
        "source",
        "source_onehot",
        "time",
        "derived_user",
        "collection_counts",
    ]
    compact = safe[safe["family"].isin(compact_families)]
    groups["safe_compact_candidate"] = compact["feature"].tolist()

    # No quoted.
    no_quoted = compact[~compact["source_cols"].str.contains("quoted_status", na=False)]
    groups["safe_compact_no_quoted"] = no_quoted["feature"].tolist()

    # Source only.
    groups["source_features"] = safe[safe["family"].str.contains("source", na=False)]["feature"].tolist()

    for name, cols in groups.items():
        cols = [c for c in cols if c in X_train_feat.columns]
        if len(cols) == 0:
            rows.append({
                "group": name,
                "n_features": 0,
                "cv_accuracy_mean": np.nan,
                "cv_accuracy_std": np.nan,
                "cv_balanced_accuracy_mean": np.nan,
                "cv_balanced_accuracy_std": np.nan,
            })
            continue

        acc_m, acc_s = cv_lr_score(X_train_feat[cols], y, "accuracy")
        bal_m, bal_s = cv_lr_score(X_train_feat[cols], y, "balanced_accuracy")
        rows.append({
            "group": name,
            "n_features": len(cols),
            "cv_accuracy_mean": acc_m,
            "cv_accuracy_std": acc_s,
            "cv_balanced_accuracy_mean": bal_m,
            "cv_balanced_accuracy_std": bal_s,
        })

    cv_df = pd.DataFrame(rows).sort_values("cv_accuracy_mean", ascending=False)
    cv_df.to_csv(out_dir / "engineered_group_cv_scores.csv", index=False)

    save_json(out_dir / "engineered_group_feature_lists.json", groups)
    return cv_df


# ============================================================
# Report
# ============================================================

def md_table(df, n=30):
    if df is None or len(df) == 0:
        return "_Aucune ligne._\n"
    try:
        return df.head(n).to_markdown(index=False) + "\n"
    except Exception:
        return "```csv\n" + df.head(n).to_csv(index=False) + "```\n"


def write_report(
    out_dir,
    X_train,
    y,
    X_test,
    raw_profile,
    cat_summary,
    eng_prof,
    eng_family,
    group_cv,
):
    label_counts = pd.Series(y).value_counts().sort_index()

    lines = []
    lines.append("# Full raw column analysis report\n\n")

    lines.append("## Dataset\n\n")
    lines.append(f"- Train rows: `{len(X_train)}`\n")
    lines.append(f"- Test rows: `{len(X_test)}`\n")
    lines.append(f"- Train columns: `{X_train.shape[1]}`\n")
    lines.append(f"- Test columns: `{X_test.shape[1]}`\n")
    lines.append(f"- Label mean P(y=1): `{np.mean(y):.5f}`\n")
    lines.append(f"- Label counts: `{dict(label_counts)}`\n\n")

    lines.append("## Raw columns: strongest numeric label AUC\n\n")
    cols = [
        "column", "family", "leakage_flags", "numeric_auc", "numeric_auc_abs",
        "numeric_corr_with_label", "numeric_parse_rate_train",
        "train_missing_rate", "test_missing_rate", "numeric_train_test_auc_abs",
    ]
    lines.append(md_table(raw_profile.sort_values("numeric_auc_abs", ascending=False)[cols], 35))

    lines.append("\n## Raw columns: strongest presence/absence label signal\n\n")
    cols = [
        "column", "family", "leakage_flags", "train_present_rate_nonempty",
        "test_present_rate_nonempty", "label_rate_if_present",
        "label_rate_if_absent", "label_delta_present_minus_absent",
        "present_rate_shift_abs",
    ]
    lines.append(md_table(raw_profile.sort_values("abs_label_delta_presence", ascending=False)[cols], 35))

    lines.append("\n## Raw columns: biggest train/test presence shift\n\n")
    cols = [
        "column", "family", "leakage_flags", "train_present_rate_nonempty",
        "test_present_rate_nonempty", "present_rate_shift_abs",
        "train_top_value", "train_top_freq",
    ]
    lines.append(md_table(raw_profile.sort_values("present_rate_shift_abs", ascending=False)[cols], 35))

    lines.append("\n## Raw columns flagged as dangerous / leakage-like\n\n")
    dangerous = raw_profile[raw_profile["leakage_flags"].astype(str).str.len() > 0]
    cols = [
        "column", "family", "leakage_flags", "train_nunique_dropna",
        "train_present_rate_nonempty", "numeric_auc_abs", "abs_label_delta_presence",
    ]
    lines.append(md_table(dangerous[cols].sort_values("numeric_auc_abs", ascending=False), 50))

    lines.append("\n## Categorical summary\n\n")
    if cat_summary is not None and len(cat_summary):
        lines.append(md_table(cat_summary.sort_values("max_abs_label_lift_top_values_min20", ascending=False), 40))
    else:
        lines.append("_No categorical summary._\n")

    lines.append("\n## Engineered features: strongest label AUC\n\n")
    cols = [
        "feature", "family", "source_cols", "auc", "auc_abs",
        "mutual_info", "corr_with_label", "train_missing_rate",
        "train_test_auc_abs", "flags",
    ]
    lines.append(md_table(eng_prof.sort_values("auc_abs", ascending=False)[cols], 50))

    lines.append("\n## Engineered features: strongest mutual information\n\n")
    lines.append(md_table(eng_prof.sort_values("mutual_info", ascending=False)[cols], 50))

    lines.append("\n## Engineered features: biggest train/test shift\n\n")
    cols_shift = [
        "feature", "family", "source_cols", "train_test_auc_abs",
        "train_test_ks", "train_test_smd", "auc_abs", "mutual_info", "flags",
    ]
    lines.append(md_table(eng_prof.sort_values("train_test_auc_abs", ascending=False)[cols_shift], 50))

    lines.append("\n## Engineered suspicious signal + shift\n\n")
    susp = eng_prof[eng_prof["flags"].str.contains("suspicious", na=False)]
    lines.append(md_table(susp[cols_shift].sort_values(["auc_abs", "train_test_auc_abs"], ascending=False), 50))

    lines.append("\n## Engineered family summary\n\n")
    lines.append(md_table(eng_family, 40))

    lines.append("\n## Logistic regression CV by engineered feature group\n\n")
    lines.append(md_table(group_cv, 50))

    lines.append("\n## Generated files\n\n")
    for p in sorted(out_dir.rglob("*.csv")):
        lines.append(f"- `{p.relative_to(out_dir)}`\n")
    lines.append("- `engineered_group_feature_lists.json`\n")
    lines.append("- `dataset_summary.json`\n")

    (out_dir / "report.md").write_text("".join(lines), encoding="utf-8")


# ============================================================
# Main
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--x-train", type=str, default=None)
    p.add_argument("--y-train", type=str, default=None)
    p.add_argument("--x-test", type=str, default=None)
    p.add_argument("--out", type=str, default="raw_column_eda_full")
    p.add_argument("--max-categorical-cols", type=int, default=100)
    p.add_argument("--zip", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = ensure_dir(args.out)
    ensure_dir(out_dir / "categorical")

    X_train, y, X_test, label_col = load_data(args)

    print("[info] train:", X_train.shape)
    print("[info] test :", X_test.shape)
    print("[info] label:", label_col, "mean=", float(np.mean(y)))

    save_json(out_dir / "dataset_summary.json", {
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
        "label_col": label_col,
        "label_mean": float(np.mean(y)),
        "label_counts": dict(pd.Series(y).value_counts().sort_index()),
        "train_columns": list(X_train.columns),
        "test_columns": list(X_test.columns),
    })

    print("[step] profiling raw columns")
    raw_profile = profile_raw_columns(X_train, y, X_test, out_dir)

    print("[step] categorical analysis")
    cat_summary = run_categorical_analysis(
        X_train,
        y,
        X_test,
        raw_profile,
        out_dir,
        max_cols=args.max_categorical_cols,
    )

    print("[step] building engineered features")
    X_train_feat, X_test_feat, feat_meta = build_engineered_features(
        X_train,
        X_test,
        raw_profile,
        out_dir,
    )

    print("[info] engineered train features:", X_train_feat.shape)
    print("[step] scoring engineered features")
    eng_prof, eng_family = score_engineered_features(
        X_train_feat,
        y,
        X_test_feat,
        feat_meta,
        out_dir,
    )

    print("[step] CV groups")
    group_cv = run_group_cv(X_train_feat, y, eng_prof, out_dir)

    print("[step] writing report")
    write_report(
        out_dir,
        X_train,
        y,
        X_test,
        raw_profile,
        cat_summary,
        eng_prof,
        eng_family,
        group_cv,
    )

    if args.zip:
        zip_path = shutil.make_archive(
            str(out_dir),
            "zip",
            root_dir=out_dir.parent,
            base_dir=out_dir.name,
        )
        print("[zip]", zip_path)

    print("[done]", out_dir / "report.md")


if __name__ == "__main__":
    main()