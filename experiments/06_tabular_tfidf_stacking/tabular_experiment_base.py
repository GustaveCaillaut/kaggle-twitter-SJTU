#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
tabular_experiment_base.py

Reusable utilities for tabular / metadata-only experiments on the Twitter role Kaggle task.

This file is intentionally independent from the Transformer training code.
It provides:
- data loading;
- V2/V3 feature construction;
- model registry for CatBoost / LightGBM / LogisticRegression;
- OOF CV evaluation;
- final full-train fit and Kaggle submission writing.

Expected data files:
    data/X_train.csv
    data/y_train.csv
    data/X_kaggle.csv
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


EMPTY_STRINGS = {"", "nan", "none", "null", "[]", "{}", "na", "n/a", "<na>"}


# ============================================================
# Configs
# ============================================================

@dataclass
class TabularRunConfig:
    run_id: str
    feature_mode: str = "v3_safe"
    model_type: str = "catboost"  # catboost, lightgbm, logreg
    seed: int = 42
    n_splits: int = 5
    val_fraction: float = 0.15
    use_oof_threshold: bool = True
    params: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# Small utilities
# ============================================================

def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def append_row_csv(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def safe_name(x: str, max_len: int = 120) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(x))[:max_len]


def find_label_column(y_df: pd.DataFrame) -> str:
    candidates = ["label", "Label", "target", "Target", "y", "Y", "class", "Class", "prediction", "Prediction"]
    for c in candidates:
        if c in y_df.columns:
            return c

    non_id_cols = [c for c in y_df.columns if c.lower() not in {"challenge_id", "id"}]
    if len(non_id_cols) == 1:
        return non_id_cols[0]

    return y_df.columns[-1]


def load_kaggle_data(
    data_dir: str | Path = "data",
    x_train: Optional[str | Path] = None,
    y_train: Optional[str | Path] = None,
    x_test: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    data_dir = Path(data_dir)
    x_train_path = Path(x_train) if x_train else data_dir / "X_train.csv"
    y_train_path = Path(y_train) if y_train else data_dir / "y_train.csv"
    x_test_path = Path(x_test) if x_test else data_dir / "X_kaggle.csv"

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
        raise ValueError("X_kaggle.csv must contain challenge_id or ID.")

    print(f"[data] X_train={X_train.shape}, y={y.shape}, X_test={X_test.shape}, y_mean={y.mean():.4f}")
    return X_train, y, X_test, test_ids


# ============================================================
# Cleaning / parsing
# ============================================================

def get_series(df: pd.DataFrame, col: str, default: str = "") -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series([default] * len(df), index=df.index)


def clean_string_series(s: pd.Series, *, missing: str = "") -> pd.Series:
    out = (
        s.astype("object")
        .where(s.notna(), "")
        .astype(str)
        .map(html.unescape)
        .str.strip()
        .str.lower()
    )
    out = out.str.replace(r"\s+", " ", regex=True)
    out = out.mask(out.isin(EMPTY_STRINGS), missing)
    return out.fillna(missing)


def clean_category_series(s: pd.Series) -> pd.Series:
    return clean_string_series(s, missing="__MISSING__").replace("", "__MISSING__")


def to_num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def bool_to_float(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype="float64")
    return (
        df[col]
        .astype(str)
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
        .fillna(0.0)
        .astype("float64")
    )


def nonempty_mask(s: pd.Series) -> pd.Series:
    ss = clean_string_series(s, missing="")
    return ss.ne("")


def has_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype="float64")
    return nonempty_mask(df[col]).astype("float64")


def parse_source_client_value(x: Any) -> str:
    if pd.isna(x):
        return "__MISSING__"
    x = html.unescape(str(x))
    m = re.search(r">([^<]+)<", x)
    if m:
        val = m.group(1).strip().lower()
    else:
        val = re.sub(r"<.*?>", " ", x)
        val = re.sub(r"\s+", " ", val).strip().lower()
    if val in EMPTY_STRINGS:
        return "__MISSING__"
    return val


def parse_source_client_series(s: pd.Series) -> pd.Series:
    return s.map(parse_source_client_value).astype(str)


def extract_domain_value(x: Any) -> str:
    if pd.isna(x):
        return "__MISSING__"
    x = html.unescape(str(x)).strip()
    if x.lower() in EMPTY_STRINGS:
        return "__MISSING__"

    # If HTML appears.
    m = re.search(r'href=["\']([^"\']+)["\']', x)
    if m:
        x = m.group(1)

    if not re.match(r"^[a-z]+://", x, flags=re.I):
        x2 = "http://" + x
    else:
        x2 = x

    try:
        netloc = urlparse(x2).netloc.lower()
        netloc = netloc.split("@")[-1]
        netloc = netloc.split(":")[0]
        netloc = re.sub(r"^www\.", "", netloc)
        if netloc in EMPTY_STRINGS or netloc == "":
            return "__MISSING__"
        return netloc
    except Exception:
        return "__MISSING__"


def extract_domain_series(s: pd.Series) -> pd.Series:
    return s.map(extract_domain_value).astype(str)


def parse_date_series(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(
        s,
        format="%a %b %d %H:%M:%S %z %Y",
        errors="coerce",
        utc=True,
    )
    fallback = pd.to_datetime(s, errors="coerce", utc=True)
    return dt.fillna(fallback)


def coalesce_text(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    out = pd.Series([""] * len(df), index=df.index, dtype="object")
    for c in cols:
        if c in df.columns:
            s = df[c].fillna("").astype(str)
            mask = out.str.len().eq(0) & s.str.len().gt(0) & ~s.str.lower().isin(["nan", "none"])
            out.loc[mask] = s.loc[mask]
    return out.fillna("").astype(str)


def clean_tweet_like_text(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .map(html.unescape)
        .str.replace(r"https?://\S+|www\.\S+", " URL ", regex=True)
        .str.replace(r"@\w+", " @USER ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def bucket_log_count_series(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").fillna(0).clip(lower=0).astype(float)
    bins = [-0.1, 0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 1e18]
    labels = [
        "0",
        "1",
        "2_3",
        "4_10",
        "11_30",
        "31_100",
        "101_300",
        "301_1k",
        "1k_3k",
        "3k_10k",
        "10k_plus",
    ]
    return pd.cut(x, bins=bins, labels=labels).astype(str).replace("nan", "__MISSING__")


# ============================================================
# Feature construction
# ============================================================

def add_num(feat: Dict[str, pd.Series], families: Dict[str, str], name: str, values: Any, family: str):
    s = pd.Series(values)
    s = pd.to_numeric(s, errors="coerce").astype("float64")
    feat[name] = s
    families[name] = family


def add_cat(feat: Dict[str, pd.Series], families: Dict[str, str], cat_cols: List[str], name: str, values: Any, family: str):
    s = pd.Series(values).astype("object")
    s = clean_category_series(s)
    feat[name] = s
    families[name] = family
    cat_cols.append(name)


def add_text_stats(feat: Dict[str, pd.Series], families: Dict[str, str], prefix: str, s: pd.Series):
    txt = clean_tweet_like_text(s)
    length = txt.str.len().replace(0, np.nan)

    add_num(feat, families, f"{prefix}__len", txt.str.len(), "text_stats")
    add_num(feat, families, f"{prefix}__word_count", txt.str.split().str.len().fillna(0), "text_stats")
    add_num(feat, families, f"{prefix}__url_count", txt.str.count(r"\bURL\b|https?://"), "text_stats")
    add_num(feat, families, f"{prefix}__mention_count", txt.str.count(r"@USER|@\w+"), "text_stats")
    add_num(feat, families, f"{prefix}__hashtag_count", txt.str.count(r"#\w+"), "text_stats")
    add_num(feat, families, f"{prefix}__exclamation_count", txt.str.count(r"!"), "text_stats")
    add_num(feat, families, f"{prefix}__question_count", txt.str.count(r"\?"), "text_stats")
    add_num(feat, families, f"{prefix}__uppercase_count", txt.str.count(r"[A-ZÀ-Ý]"), "text_stats")
    add_num(feat, families, f"{prefix}__uppercase_ratio", txt.str.count(r"[A-ZÀ-Ý]") / length, "text_stats")
    add_num(feat, families, f"{prefix}__digit_count", txt.str.count(r"\d"), "text_stats")
    add_num(
        feat,
        families,
        f"{prefix}__emoji_like_count",
        txt.str.count(r"[^\w\s,.!?;:'\"@#/\-()À-ÿ]"),
        "text_stats",
    )


def build_one_metadata_frame(df: pd.DataFrame, *, mode: str) -> Tuple[pd.DataFrame, List[str], Dict[str, str]]:
    """
    Build one train or test frame.

    Modes:
        v2_full
        v2_no_source
        v2_no_quoted
        v3_safe
        v3_safe_no_source
        v3_aggressive
    """
    feat: Dict[str, pd.Series] = {}
    families: Dict[str, str] = {}
    cat_cols: List[str] = []

    include_source = mode not in {"v2_no_source", "v3_safe_no_source"}
    include_quoted = mode in {"v2_full"}
    include_v3_safe = mode in {"v3_safe", "v3_safe_no_source", "v3_aggressive"}
    include_v3_aggressive = mode == "v3_aggressive"

    # ---------------------------
    # Numeric user/tweet core
    # ---------------------------
    numeric_cols = [
        "user.listed_count",
        "user.favourites_count",
        "user.statuses_count",
        "retweet_count",
        "favorite_count",
        "quote_count",
        "reply_count",
    ]

    for col in numeric_cols:
        x = to_num(df, col).clip(lower=0)
        add_num(feat, families, f"raw__{col}", x, "numeric_core")
        add_num(feat, families, f"log1p__{col}", np.log1p(x), "numeric_core")

        # Buckets are useful for CatBoost and optional one-hot models.
        if include_v3_safe and col.startswith("user."):
            add_cat(feat, families, cat_cols, f"bucket__{col}", bucket_log_count_series(x), "count_buckets")

    # ---------------------------
    # Booleans
    # ---------------------------
    bool_cols = [
        "is_quote_status",
        "truncated",
        "retweeted",
        "favorited",
        "possibly_sensitive",
        "user.geo_enabled",
        "user.default_profile",
        "user.default_profile_image",
        "user.protected",
        "user.is_translator",
        "user.profile_background_tile",
        "user.profile_use_background_image",
        "user.contributors_enabled",
        "user.verified",
    ]
    for col in bool_cols:
        add_num(feat, families, f"bool__{col}", bool_to_float(df, col), "bool_flags")

    # ---------------------------
    # Presence flags
    # ---------------------------
    presence_cols = [
        "user.description",
        "user.location",
        "user.url",
        "user.profile_banner_url",
        "user.profile_background_image_url",
        "user.profile_background_image_url_https",
        "entities.urls",
        "entities.hashtags",
        "entities.user_mentions",
        "entities.media",
        "extended_entities.media",
        "extended_tweet.entities.urls",
        "extended_tweet.entities.hashtags",
        "extended_tweet.entities.user_mentions",
        "extended_tweet.entities.media",
        "extended_tweet.extended_entities.media",
        "in_reply_to_status_id",
        "in_reply_to_user_id",
        "in_reply_to_screen_name",
        "place",
        "geo",
        "coordinates",
        "place.country_code",
        "place.place_type",
    ]
    for col in presence_cols:
        add_num(feat, families, f"has__{col}", has_col(df, col), "presence_flags")

    # ---------------------------
    # Time/account age and ratios
    # ---------------------------
    if "created_at" in df.columns:
        tweet_dt = parse_date_series(df["created_at"])
        add_num(feat, families, "tweet_hour", tweet_dt.dt.hour.fillna(-1), "time")
        add_num(feat, families, "tweet_dayofweek", tweet_dt.dt.dayofweek.fillna(-1), "time")
        add_num(feat, families, "tweet_month", tweet_dt.dt.month.fillna(-1), "time")
        if include_v3_safe:
            add_cat(feat, families, cat_cols, "cat__tweet_hour", tweet_dt.dt.hour.fillna(-1).astype(int).astype(str), "time_cat")
            add_cat(feat, families, cat_cols, "cat__tweet_dayofweek", tweet_dt.dt.dayofweek.fillna(-1).astype(int).astype(str), "time_cat")
    else:
        tweet_dt = None

    if "created_at" in df.columns and "user.created_at" in df.columns:
        user_dt = parse_date_series(df["user.created_at"])
        age_days = (tweet_dt - user_dt).dt.total_seconds() / (3600 * 24)
        age_days = age_days.where(age_days >= 0, np.nan)
        age_safe = age_days.fillna(0)

        add_num(feat, families, "account_age_days", age_safe, "time_account")
        add_num(feat, families, "log1p_account_age_days", np.log1p(age_safe), "time_account")
        add_num(feat, families, "user_created_year", user_dt.dt.year.fillna(-1), "time_account")

        if include_v3_safe:
            add_cat(feat, families, cat_cols, "bucket__account_age_days", bucket_log_count_series(age_safe), "count_buckets")
            add_cat(feat, families, cat_cols, "cat__user_created_year", user_dt.dt.year.fillna(-1).astype(int).astype(str), "time_cat")

        listed = to_num(df, "user.listed_count").clip(lower=0)
        favs = to_num(df, "user.favourites_count").clip(lower=0)
        statuses = to_num(df, "user.statuses_count").clip(lower=0)

        denom_age = age_days.replace(0, np.nan)
        denom_statuses = statuses.replace(0, np.nan)

        ratios = {
            "listed_per_account_day": listed / denom_age,
            "statuses_per_account_day": statuses / denom_age,
            "favourites_per_account_day": favs / denom_age,
            "listed_per_status": listed / denom_statuses,
            "favourites_per_status": favs / denom_statuses,
        }
        for name, r in ratios.items():
            add_num(feat, families, f"ratio__{name}", r, "user_ratios")
            add_num(feat, families, f"log1p_ratio__{name}", np.log1p(r.clip(lower=0)), "user_ratios")

    # ---------------------------
    # Source
    # ---------------------------
    if include_source and "source" in df.columns:
        src = parse_source_client_series(df["source"])
        add_cat(feat, families, cat_cols, "cat__source_client", src, "source")

    # ---------------------------
    # Text stats
    # ---------------------------
    main_text = coalesce_text(df, ["full_text", "expanded_text", "extended_tweet.full_text", "text"])
    bio = get_series(df, "user.description")
    location = get_series(df, "user.location")

    add_text_stats(feat, families, "main_text", main_text)
    add_text_stats(feat, families, "bio", bio)
    add_text_stats(feat, families, "location", location)

    # ---------------------------
    # V3 safe categoricals
    # ---------------------------
    if include_v3_safe:
        # Domain of profile URL.
        add_cat(
            feat,
            families,
            cat_cols,
            "cat__user_url_domain",
            extract_domain_series(get_series(df, "user.url")),
            "v3_safe_cat",
        )

        # Location exact-ish but normalized.
        loc_clean = clean_category_series(get_series(df, "user.location"))
        add_cat(feat, families, cat_cols, "cat__user_location_clean", loc_clean, "v3_safe_cat")

        # Default profile image flag. This is more robust than exact URL.
        profile_img = clean_string_series(get_series(df, "user.profile_image_url"), missing="")
        default_img = profile_img.str.contains("default_profile_images|default_profile", regex=True, na=False).astype(float)
        add_num(feat, families, "profile_image_is_default", default_img, "v3_safe_flags")

        # A coarse category for image host/default, not exact URL.
        img_kind = np.where(default_img.astype(bool), "default", np.where(profile_img.ne(""), "custom", "__MISSING__"))
        add_cat(feat, families, cat_cols, "cat__profile_image_kind", pd.Series(img_kind, index=df.index), "v3_safe_cat")

    # ---------------------------
    # V3 aggressive categoricals
    # ---------------------------
    if include_v3_aggressive:
        aggressive_cols = [
            "in_reply_to_user_id",
            "in_reply_to_user_id_str",
            "in_reply_to_screen_name",
            "place.country_code",
            "place.place_type",
            "user.lang",
            "lang",
            "user.profile_link_color",
            "user.profile_background_color",
            "user.profile_sidebar_fill_color",
            "user.profile_sidebar_border_color",
            "user.profile_text_color",
        ]
        for col in aggressive_cols:
            add_cat(feat, families, cat_cols, f"cat__{col}", get_series(df, col), "v3_aggressive_cat")

    # ---------------------------
    # Minimal quoted / quoted light for v2_full only
    # ---------------------------
    if include_quoted:
        quoted_presence_cols = [
            "quoted_status_id",
            "quoted_status_id_str",
            "quoted_status",
            "quoted_status.text",
            "quoted_status.extended_tweet.full_text",
            "quoted_status_permalink.url",
        ]
        for col in quoted_presence_cols:
            add_num(feat, families, f"has__{col}", has_col(df, col), "quoted_minimal")

        q_bool_cols = [
            "quoted_status.is_quote_status",
            "quoted_status.truncated",
            "quoted_status.user.verified",
            "quoted_status.user.geo_enabled",
            "quoted_status.user.default_profile",
            "quoted_status.user.default_profile_image",
        ]
        for col in q_bool_cols:
            add_num(feat, families, f"bool__{col}", bool_to_float(df, col), "quoted_light")

        q_text = coalesce_text(df, ["quoted_status.extended_tweet.full_text", "quoted_status.full_text", "quoted_status.text"])
        add_text_stats(feat, families, "quoted_text", q_text)

    out = pd.DataFrame(feat, index=df.index)
    out = out.replace([np.inf, -np.inf], np.nan)

    # Ensure categoricals are strings and numeric columns are numeric.
    for c in cat_cols:
        out[c] = clean_category_series(out[c])

    return out, cat_cols, families


def build_metadata_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mode: str,
    output_dir: str | Path,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], Dict[str, Any]]:
    """
    Build metadata features and cache them.
    """
    output_dir = Path(output_dir)
    cache_dir = ensure_dir(output_dir / "metadata_cache")
    cache_path = cache_dir / f"metadata_{mode}.joblib"

    if cache_path.exists() and not force_rebuild:
        obj = joblib.load(cache_path)
        return obj["X_train"], obj["X_test"], obj["cat_cols"], obj["feature_info"]

    Xtr, cat_tr, fam_tr = build_one_metadata_frame(train_df, mode=mode)
    Xte, cat_te, fam_te = build_one_metadata_frame(test_df, mode=mode)

    all_cols = sorted(set(Xtr.columns) | set(Xte.columns))
    Xtr = Xtr.reindex(columns=all_cols)
    Xte = Xte.reindex(columns=all_cols)

    cat_cols = sorted(set(cat_tr) | set(cat_te))
    cat_cols = [c for c in cat_cols if c in all_cols]

    # Fill missing values.
    for c in all_cols:
        if c in cat_cols:
            Xtr[c] = clean_category_series(Xtr[c])
            Xte[c] = clean_category_series(Xte[c])
        else:
            Xtr[c] = pd.to_numeric(Xtr[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
            Xte[c] = pd.to_numeric(Xte[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)

    # Remove exact constants on train.
    nunique = Xtr.nunique(dropna=False)
    keep_cols = nunique[nunique > 1].index.tolist()
    Xtr = Xtr[keep_cols].copy()
    Xte = Xte[keep_cols].copy()
    cat_cols = [c for c in cat_cols if c in keep_cols]

    families = {}
    families.update(fam_tr)
    families.update(fam_te)
    families = {c: families.get(c, "unknown") for c in keep_cols}

    feature_info = {
        "mode": mode,
        "columns": keep_cols,
        "cat_cols": cat_cols,
        "num_cols": [c for c in keep_cols if c not in cat_cols],
        "families": families,
        "n_features": len(keep_cols),
        "n_cat_features": len(cat_cols),
    }

    joblib.dump(
        {
            "X_train": Xtr,
            "X_test": Xte,
            "cat_cols": cat_cols,
            "feature_info": feature_info,
        },
        cache_path,
    )

    print(f"[features] mode={mode} n={len(keep_cols)} cat={len(cat_cols)} cache={cache_path}")
    return Xtr, Xte, cat_cols, feature_info


# ============================================================
# Models
# ============================================================

def make_onehot_encoder():
    """
    sklearn OneHotEncoder changed 'sparse' -> 'sparse_output' in recent versions.
    """
    try:
        return OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=True)
    except TypeError:
        try:
            return OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse=True)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore", sparse=True)


def build_logreg_pipeline(num_cols: List[str], cat_cols: List[str], params: Dict[str, Any], seed: int):
    C = params.get("C", 1.0)
    max_iter = params.get("max_iter", 5000)

    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                    ("onehot", make_onehot_encoder()),
                ]),
                cat_cols,
            )
        )

    pre = ColumnTransformer(transformers, remainder="drop")

    clf = LogisticRegression(
        C=C,
        max_iter=max_iter,
        class_weight=params.get("class_weight", "balanced"),
        solver=params.get("solver", "saga"),
        n_jobs=params.get("n_jobs", -1),
        random_state=seed,
        verbose=0,
    )

    return Pipeline([("preprocess", pre), ("model", clf)])


def build_model(
    cfg: TabularRunConfig,
    X_train: pd.DataFrame,
    cat_cols: List[str],
):
    model_type = cfg.model_type.lower()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    if model_type == "logreg":
        return build_logreg_pipeline(num_cols, cat_cols, cfg.params, cfg.seed), None

    if model_type == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as e:
            raise ImportError("CatBoost is not installed. Run: pip install catboost") from e

        params = {
            "iterations": cfg.params.get("iterations", 3000),
            "depth": cfg.params.get("depth", 6),
            "learning_rate": cfg.params.get("learning_rate", 0.03),
            "loss_function": "Logloss",
            "eval_metric": cfg.params.get("eval_metric", "Accuracy"),
            "random_seed": cfg.seed,
            "verbose": cfg.params.get("verbose", 100),
            "allow_writing_files": False,
            "auto_class_weights": cfg.params.get("auto_class_weights", "Balanced"),
            "l2_leaf_reg": cfg.params.get("l2_leaf_reg", 3.0),
            "random_strength": cfg.params.get("random_strength", 1.0),
            "border_count": cfg.params.get("border_count", 128),
        }
        # Let explicit extra params override defaults.
        for k, v in cfg.params.items():
            if k not in {"early_stopping_rounds", "verbose"}:
                params[k] = v

        model = CatBoostClassifier(**params)
        cat_idx = [X_train.columns.get_loc(c) for c in cat_cols]
        return model, cat_idx

    if model_type == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError as e:
            raise ImportError("LightGBM is not installed. Run: pip install lightgbm") from e

        params = {
            "n_estimators": cfg.params.get("n_estimators", 2000),
            "learning_rate": cfg.params.get("learning_rate", 0.03),
            "num_leaves": cfg.params.get("num_leaves", 31),
            "max_depth": cfg.params.get("max_depth", -1),
            "subsample": cfg.params.get("subsample", 0.85),
            "colsample_bytree": cfg.params.get("colsample_bytree", 0.85),
            "reg_alpha": cfg.params.get("reg_alpha", 0.0),
            "reg_lambda": cfg.params.get("reg_lambda", 1.0),
            "class_weight": cfg.params.get("class_weight", "balanced"),
            "random_state": cfg.seed,
            "n_jobs": cfg.params.get("n_jobs", -1),
            "objective": "binary",
            "verbosity": -1,
        }
        for k, v in cfg.params.items():
            if k not in {"early_stopping_rounds", "verbose"}:
                params[k] = v

        model = lgb.LGBMClassifier(**params)
        return model, cat_cols

    raise ValueError(f"Unknown model_type: {cfg.model_type}")


def prepare_for_model(model_type: str, X: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
    """
    CatBoost accepts string categorical columns.
    LightGBM prefers pandas category dtype.
    Logistic pipeline handles raw dataframe.
    """
    X = X.copy()
    model_type = model_type.lower()

    if model_type == "lightgbm":
        for c in cat_cols:
            X[c] = clean_category_series(X[c]).astype("category")
    else:
        for c in cat_cols:
            X[c] = clean_category_series(X[c]).astype(str)

    for c in X.columns:
        if c not in cat_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)

    return X


def fit_model(
    cfg: TabularRunConfig,
    model: Any,
    cat_spec: Any,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
):
    model_type = cfg.model_type.lower()

    if model_type == "catboost":
        fit_kwargs = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = (X_val, y_val)
            fit_kwargs["early_stopping_rounds"] = cfg.params.get("early_stopping_rounds", 150)
            fit_kwargs["use_best_model"] = True
        model.fit(X_tr, y_tr, cat_features=cat_spec, **fit_kwargs)
        return model

    if model_type == "lightgbm":
        fit_kwargs = {}
        if X_val is not None and y_val is not None:
            try:
                import lightgbm as lgb
                fit_kwargs["eval_set"] = [(X_val, y_val)]
                fit_kwargs["eval_metric"] = "binary_logloss"
                fit_kwargs["categorical_feature"] = cat_spec
                fit_kwargs["callbacks"] = [
                    lgb.early_stopping(cfg.params.get("early_stopping_rounds", 100), verbose=False),
                    lgb.log_evaluation(cfg.params.get("verbose", 100)),
                ]
            except Exception:
                pass
        model.fit(X_tr, y_tr, **fit_kwargs)
        return model

    # sklearn pipeline.
    model.fit(X_tr, y_tr)
    return model


def predict_proba_1(model: Any, X: pd.DataFrame) -> np.ndarray:
    p = model.predict_proba(X)
    if p.ndim == 2:
        return p[:, 1]
    return np.asarray(p).reshape(-1)


def best_threshold_by_accuracy(y_true: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    thresholds = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 199)))
    best_t = 0.5
    best_acc = accuracy_score(y_true, (p >= 0.5).astype(int))
    for t in thresholds:
        acc = accuracy_score(y_true, (p >= t).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return best_t, float(best_acc)


def model_feature_importance(model: Any, X_train: pd.DataFrame, cat_cols: List[str], model_type: str) -> Optional[pd.DataFrame]:
    model_type = model_type.lower()
    try:
        if model_type == "catboost":
            imp = model.get_feature_importance()
            return pd.DataFrame({"feature": X_train.columns, "importance": imp}).sort_values("importance", ascending=False)

        if model_type == "lightgbm":
            booster = model.booster_
            imp = booster.feature_importance(importance_type="gain")
            return pd.DataFrame({"feature": X_train.columns, "importance": imp}).sort_values("importance", ascending=False)

        # For logreg pipeline, feature names are transformed. This is optional and can be expensive.
        return None
    except Exception as e:
        print(f"[warning] feature importance failed: {e}")
        return None


# ============================================================
# Experiment runner
# ============================================================

def run_one_tabular_experiment(
    cfg: TabularRunConfig,
    X_train_raw: pd.DataFrame,
    y: np.ndarray,
    X_test_raw: pd.DataFrame,
    test_ids: np.ndarray,
    output_dir: str | Path,
    force_features: bool = False,
) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    run_dir = ensure_dir(output_dir / "runs" / cfg.run_id)
    done_path = run_dir / "DONE"
    failed_path = run_dir / "FAILED"

    if done_path.exists():
        print(f"[skip] {cfg.run_id} already DONE")
        return {"run_id": cfg.run_id, "status": "SKIPPED"}

    print("\n" + "=" * 100)
    print(f"[run] {cfg.run_id}")
    print("=" * 100)
    print(cfg)

    save_json(run_dir / "config.json", asdict(cfg))
    start = time.time()

    try:
        X_train, X_test, cat_cols, feature_info = build_metadata_features(
            X_train_raw,
            X_test_raw,
            mode=cfg.feature_mode,
            output_dir=output_dir,
            force_rebuild=force_features,
        )
        save_json(run_dir / "feature_info.json", feature_info)

        X_train_m = prepare_for_model(cfg.model_type, X_train, cat_cols)
        X_test_m = prepare_for_model(cfg.model_type, X_test, cat_cols)

        skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)
        oof = np.zeros(len(y), dtype=float)
        fold_rows = []
        best_iterations = []

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train_m, y), start=1):
            print(f"\n[fold {fold}/{cfg.n_splits}] {cfg.run_id}")
            model, cat_spec = build_model(cfg, X_train_m, cat_cols)

            fit_model(
                cfg,
                model,
                cat_spec,
                X_train_m.iloc[tr_idx],
                y[tr_idx],
                X_train_m.iloc[va_idx],
                y[va_idx],
            )

            p_val = predict_proba_1(model, X_train_m.iloc[va_idx])
            oof[va_idx] = p_val
            pred_val = (p_val >= 0.5).astype(int)

            fold_acc = accuracy_score(y[va_idx], pred_val)
            fold_bal = balanced_accuracy_score(y[va_idx], pred_val)
            try:
                fold_ll = log_loss(y[va_idx], p_val)
            except Exception:
                fold_ll = np.nan

            best_iter = None
            if cfg.model_type.lower() == "catboost":
                try:
                    best_iter = model.get_best_iteration()
                except Exception:
                    pass
            elif cfg.model_type.lower() == "lightgbm":
                best_iter = getattr(model, "best_iteration_", None)

            if best_iter is not None and best_iter > 0:
                best_iterations.append(int(best_iter))

            row = {
                "timestamp": now_str(),
                "run_id": cfg.run_id,
                "fold": fold,
                "val_acc": fold_acc,
                "val_bal_acc": fold_bal,
                "val_logloss": fold_ll,
                "best_iteration": best_iter,
                **asdict(cfg),
            }
            fold_rows.append(row)
            append_row_csv(output_dir / "fold_results.csv", row)

            print(f"[fold {fold}] acc={fold_acc:.5f} bal={fold_bal:.5f} logloss={fold_ll:.5f} best_iter={best_iter}")

        oof_pred = (oof >= 0.5).astype(int)
        oof_acc = accuracy_score(y, oof_pred)
        oof_bal = balanced_accuracy_score(y, oof_pred)
        oof_logloss = log_loss(y, oof)
        best_t, best_t_acc = best_threshold_by_accuracy(y, oof)

        print("\n[oof]")
        print(f"acc@0.5={oof_acc:.5f} bal={oof_bal:.5f} logloss={oof_logloss:.5f}")
        print(f"best_threshold={best_t:.5f} best_acc={best_t_acc:.5f}")

        oof_df = pd.DataFrame({
            "index": np.arange(len(y)),
            "y_true": y,
            "proba_1": oof,
            "Prediction_05": oof_pred,
            "Prediction_best_threshold": (oof >= best_t).astype(int),
        })
        oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)

        # Final model on full train.
        final_cfg = dataclasses.replace(cfg)
        if best_iterations and cfg.model_type.lower() in {"catboost", "lightgbm"}:
            # Slightly conservative: median best iteration + 10%.
            final_iter = int(np.median(best_iterations) * 1.10)
            final_iter = max(final_iter, 50)
            if cfg.model_type.lower() == "catboost":
                final_cfg.params = dict(cfg.params)
                final_cfg.params["iterations"] = final_iter
                final_cfg.params.pop("early_stopping_rounds", None)
            elif cfg.model_type.lower() == "lightgbm":
                final_cfg.params = dict(cfg.params)
                final_cfg.params["n_estimators"] = final_iter
                final_cfg.params.pop("early_stopping_rounds", None)
            print(f"[final] using final_iter={final_iter} from CV best_iterations={best_iterations}")

        final_model, final_cat_spec = build_model(final_cfg, X_train_m, cat_cols)
        fit_model(final_cfg, final_model, final_cat_spec, X_train_m, y, None, None)

        test_p = predict_proba_1(final_model, X_test_m)
        test_pred_05 = (test_p >= 0.5).astype(int)
        test_pred_best = (test_p >= best_t).astype(int)

        prob_df = pd.DataFrame({
            "ID": test_ids,
            "proba_1": test_p,
            "proba_0": 1.0 - test_p,
            "Prediction": test_pred_05,
            "Prediction_oof_threshold": test_pred_best,
        })
        prob_path = run_dir / "probabilities.csv"
        sub_path = run_dir / "submission.csv"
        sub_best_path = run_dir / "submission_oof_threshold.csv"

        prob_df.to_csv(prob_path, index=False)
        prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)
        prob_df[["ID", "Prediction_oof_threshold"]].rename(
            columns={"Prediction_oof_threshold": "Prediction"}
        ).to_csv(sub_best_path, index=False)

        joblib.dump(final_model, run_dir / "model.joblib")

        imp_df = model_feature_importance(final_model, X_train_m, cat_cols, cfg.model_type)
        if imp_df is not None:
            imp_df.to_csv(run_dir / "feature_importance.csv", index=False)

        elapsed = time.time() - start
        final_row = {
            "timestamp": now_str(),
            "run_id": cfg.run_id,
            "status": "OK",
            "feature_mode": cfg.feature_mode,
            "model_type": cfg.model_type,
            "oof_acc": oof_acc,
            "oof_bal_acc": oof_bal,
            "oof_logloss": oof_logloss,
            "oof_best_threshold": best_t,
            "oof_best_threshold_acc": best_t_acc,
            "n_features": X_train_m.shape[1],
            "n_cat_features": len(cat_cols),
            "best_iterations": "|".join(map(str, best_iterations)),
            "elapsed_sec": elapsed,
            "submission_file": str(sub_path),
            "submission_oof_threshold_file": str(sub_best_path),
            "probabilities_file": str(prob_path),
            **asdict(cfg),
        }

        append_row_csv(output_dir / "global_results.csv", final_row)
        save_json(run_dir / "result.json", final_row)

        done_path.write_text(f"done at {now_str()}\n", encoding="utf-8")
        if failed_path.exists():
            failed_path.unlink()

        print(f"[done] {cfg.run_id}")
        print(f"[submission] {sub_path}")
        print(f"[submission_oof_threshold] {sub_best_path}")

        return final_row

    except Exception as e:
        import traceback
        err = traceback.format_exc()
        failed_path.write_text(err, encoding="utf-8")
        row = {
            "timestamp": now_str(),
            "run_id": cfg.run_id,
            "status": "FAILED",
            "error": repr(e),
            "traceback_file": str(failed_path),
            **asdict(cfg),
        }
        append_row_csv(output_dir / "global_results.csv", row)
        print(f"[FAILED] {cfg.run_id}")
        print(err)
        raise


def run_tabular_experiments(
    runs: List[TabularRunConfig],
    data_dir: str | Path = "data",
    output_dir: str | Path = "outputs_tabular",
    x_train: Optional[str | Path] = None,
    y_train: Optional[str | Path] = None,
    x_test: Optional[str | Path] = None,
    only_run: Optional[List[str]] = None,
    continue_on_error: bool = True,
    force_features: bool = False,
):
    output_dir = ensure_dir(output_dir)
    ensure_dir(output_dir / "runs")

    X_train, y, X_test, test_ids = load_kaggle_data(
        data_dir=data_dir,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
    )

    save_json(output_dir / "all_run_configs.json", {"runs": [asdict(r) for r in runs]})

    if only_run:
        requested = set(only_run)
        missing = requested - {r.run_id for r in runs}
        if missing:
            print(f"[warning] requested runs not found: {sorted(missing)}")
        runs = [r for r in runs if r.run_id in requested]

    print(f"[runs] {len(runs)} configured")
    for i, cfg in enumerate(runs, start=1):
        print(f"\n########## RUN {i}/{len(runs)}: {cfg.run_id} ##########")
        try:
            run_one_tabular_experiment(
                cfg,
                X_train_raw=X_train,
                y=y,
                X_test_raw=X_test,
                test_ids=test_ids,
                output_dir=output_dir,
                force_features=force_features,
            )
        except Exception:
            if not continue_on_error:
                raise

    print("\nAll requested tabular runs finished.")
    print(f"Global results: {output_dir / 'global_results.csv'}")
