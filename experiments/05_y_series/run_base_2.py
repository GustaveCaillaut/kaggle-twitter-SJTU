#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_notebook_style_transformer_sweep.py

Notebook-faithful cluster sweep for the Twitter Influencer/Observer Kaggle challenge.

Expected files:
    data/X_train.csv
    data/y_train.csv
    data/X_kaggle.csv

This script intentionally stays close to the notebook that worked best:
    - main tweet text is passed as sequence 1;
    - auxiliary text is passed with tokenizer(text_pair=...);
    - default model representation is last_hidden_state[:, 0, :] (CLS/<s>);
    - metadata preprocessing follows the notebook by default;
    - class weights are used by default;
    - encoder LR and head LR are separated.

Typical launch in tmux:
    python run_notebook_style_transformer_sweep.py --data-dir data --output-dir outputs_notebook_sweep --num-workers 2 2>&1 | tee notebook_sweep.log

Useful variants:
    # Run only the exact notebook-style baseline:
    python run_notebook_style_transformer_sweep.py --only-run N0_exact_notebook_txlmr_l192

    # Train on all train rows directly:
    python run_notebook_style_transformer_sweep.py --train-mode full

    # First choose best epoch on validation, then retrain that run on all train rows:
    python run_notebook_style_transformer_sweep.py --train-mode split_full
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import html
import json
import math
import os
import random
import re
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


# ============================================================
# General utilities
# ============================================================

def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_row_csv(path: str | Path, row: Dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df = pd.DataFrame([row])
    if path.exists():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def safe_name(x: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(x))


def find_label_column(y_df: pd.DataFrame) -> str:
    candidates = ["label", "Label", "target", "Target", "y", "Y", "class", "Class", "prediction", "Prediction"]
    for c in candidates:
        if c in y_df.columns:
            return c
    # Fallback: first column.
    return y_df.columns[0]


def coalesce_text(df: pd.DataFrame, candidates: List[str]) -> pd.Series:
    """Return the first non-empty string among candidates, row-wise."""
    out = pd.Series([""] * len(df), index=df.index, dtype="object")
    for c in candidates:
        if c in df.columns:
            s = df[c].fillna("").astype(str)
            mask = out.str.len().eq(0) & s.str.len().gt(0) & ~s.str.lower().isin(["nan", "none"])
            out.loc[mask] = s.loc[mask]
    return out.fillna("").astype(str)


def clean_tweet_text(s: pd.Series) -> pd.Series:
    """Notebook-style light cleaning: keep style, normalize URLs and mentions."""
    s = s.fillna("").astype(str)
    s = s.str.replace(r"https?://\S+|www\.\S+", " URL ", regex=True)
    s = s.str.replace(r"@\w+", " @USER ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def parse_source_client(x) -> str:
    """Transform Twitter HTML source into readable client name."""
    if pd.isna(x):
        return "MISSING"
    x = html.unescape(str(x))
    m = re.search(r">([^<]+)<", x)
    if m:
        return m.group(1).strip()
    x = re.sub(r"<.*?>", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x if x else "MISSING"


def clean_short_text(x) -> str:
    if pd.isna(x):
        return ""
    x = html.unescape(str(x))
    x = re.sub(r"\s+", " ", x).strip()
    if x.lower() in {"nan", "none"}:
        return ""
    return x


# ============================================================
# Text construction: notebook-like text_pair
# ============================================================

def build_main_aux_texts(df: pd.DataFrame, pair_variant: str) -> Tuple[List[str], List[str]]:
    """
    Build (main_text, aux_text), using tokenizer(text_pair=aux_text).

    pair_variant:
        bio_quoted           : exact notebook style, "BIO: ... QUOTED: ..."
        empty                : no auxiliary sequence
        bio_only             : only user bio
        quoted_only          : only quoted tweet text
        bio_quoted_source    : bio + quoted + source/lang
        source_lang          : source/lang only
        rich_aux             : bio + quoted + source/lang/user_lang/location
    """
    main_text_candidates = ["full_text", "expanded_text", "extended_tweet.full_text", "text"]
    quoted_text_candidates = ["quoted_status.extended_tweet.full_text", "quoted_status.full_text", "quoted_status.text"]

    main_text = clean_tweet_text(coalesce_text(df, main_text_candidates))
    quoted_text = clean_tweet_text(coalesce_text(df, quoted_text_candidates))

    if "user.description" in df.columns:
        bio = clean_tweet_text(df["user.description"].fillna("").astype(str))
    else:
        bio = pd.Series([""] * len(df), index=df.index, dtype="object")

    if "source" in df.columns:
        source = df["source"].map(parse_source_client).fillna("").astype(str)
    else:
        source = pd.Series([""] * len(df), index=df.index, dtype="object")

    lang = coalesce_text(df, ["lang"])
    user_lang = coalesce_text(df, ["user.lang"])
    location = clean_tweet_text(coalesce_text(df, ["user.location"]))

    if pair_variant == "bio_quoted":
        aux = "BIO: " + bio + " QUOTED: " + quoted_text
    elif pair_variant == "empty":
        aux = pd.Series([""] * len(df), index=df.index, dtype="object")
    elif pair_variant == "bio_only":
        aux = "BIO: " + bio
    elif pair_variant == "quoted_only":
        aux = "QUOTED: " + quoted_text
    elif pair_variant == "bio_quoted_source":
        aux = "BIO: " + bio + " QUOTED: " + quoted_text + " SOURCE: " + source + " LANG: " + lang
    elif pair_variant == "source_lang":
        aux = "SOURCE: " + source + " LANG: " + lang
    elif pair_variant == "rich_aux":
        aux = (
            "BIO: " + bio
            + " QUOTED: " + quoted_text
            + " SOURCE: " + source
            + " LANG: " + lang
            + " USER_LANG: " + user_lang
            + " LOCATION: " + location
        )
    else:
        raise ValueError(f"Unknown pair_variant: {pair_variant}")

    aux = aux.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return main_text.tolist(), aux.tolist()


# ============================================================
# Notebook-style metadata preprocessing, with feature-mode variants
# ============================================================

def bool_to_float(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    return (
        s.astype(str)
         .str.lower()
         .map({"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0})
         .fillna(0.0)
         .astype(float)
    )


def not_empty_indicator(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    s = df[col]
    out = s.notna() & ~s.astype(str).str.lower().isin(["", "nan", "none", "[]", "{}"])
    return out.astype(float)


def safe_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def add_notebook_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Create dl_main_text and dl_aux_text exactly as the notebook baseline."""
    df = df.copy()
    main, aux = build_main_aux_texts(df, pair_variant="bio_quoted")
    df["dl_main_text"] = main
    df["dl_aux_text"] = aux
    return df


def build_base_metadata_frame(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Build the same base feature table as the notebook before filtering/scaling.
    Then metadata modes select columns from this table.
    """
    train_df = train_df.copy()
    test_df = test_df.copy()
    if "dl_main_text" not in train_df.columns:
        train_df = add_notebook_text_columns(train_df)
    if "dl_main_text" not in test_df.columns:
        test_df = add_notebook_text_columns(test_df)

    numeric_cols = [
        "retweet_count", "favorite_count", "quote_count", "reply_count",
        "user.listed_count", "user.favourites_count", "user.statuses_count",
        "quoted_status.retweet_count", "quoted_status.favorite_count", "quoted_status.quote_count", "quoted_status.reply_count",
        "quoted_status.user.followers_count", "quoted_status.user.friends_count",
        "quoted_status.user.listed_count", "quoted_status.user.favourites_count", "quoted_status.user.statuses_count",
    ]

    bool_cols = [
        "is_quote_status", "truncated", "retweeted", "favorited", "possibly_sensitive",
        "user.geo_enabled", "user.default_profile", "user.default_profile_image", "user.protected",
        "quoted_status.is_quote_status", "quoted_status.truncated",
        "quoted_status.user.verified", "quoted_status.user.geo_enabled",
        "quoted_status.user.default_profile", "quoted_status.user.default_profile_image",
    ]

    presence_cols = [
        "user.description", "user.location", "user.url", "user.profile_banner_url",
        "entities.urls", "entities.hashtags", "entities.user_mentions", "extended_entities.media",
        "quoted_status_id", "quoted_status.text", "quoted_status.extended_tweet.full_text",
        "in_reply_to_status_id", "in_reply_to_user_id", "in_reply_to_screen_name",
        "place", "geo", "coordinates",
    ]

    def make_one(df: pd.DataFrame, source_freq: Optional[Dict[str, float]] = None) -> Tuple[pd.DataFrame, Dict[str, float]]:
        feat = pd.DataFrame(index=df.index)

        for c in numeric_cols:
            if c in df.columns:
                x = safe_numeric(df, c).fillna(0).clip(lower=0)
                feat[f"log1p__{c}"] = np.log1p(x)

        for c in bool_cols:
            if c in df.columns:
                feat[f"bool__{c}"] = bool_to_float(df[c])

        for c in presence_cols:
            feat[f"has__{c}"] = not_empty_indicator(df, c)

        text = df["dl_main_text"].fillna("").astype(str)
        bio = df["user.description"].fillna("").astype(str) if "user.description" in df.columns else pd.Series([""] * len(df), index=df.index)

        feat["text_len"] = text.str.len().astype(float)
        feat["text_word_count"] = text.str.split().str.len().fillna(0).astype(float)
        feat["text_hashtag_count"] = text.str.count(r"#\w+").astype(float)
        feat["text_mention_count"] = text.str.count(r"@USER|@\w+").astype(float)
        feat["text_url_count"] = text.str.count(r"URL|https?://").astype(float)
        feat["bio_len"] = bio.str.len().astype(float)
        feat["bio_word_count"] = bio.str.split().str.len().fillna(0).astype(float)

        if "created_at" in df.columns:
            # Try explicit Twitter format, then fallback.
            tweet_dt = pd.to_datetime(df["created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
            fallback = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
            tweet_dt = tweet_dt.fillna(fallback)
            feat["tweet_hour"] = tweet_dt.dt.hour.fillna(-1).astype(float)
            feat["tweet_dayofweek"] = tweet_dt.dt.dayofweek.fillna(-1).astype(float)
        else:
            tweet_dt = None

        if "created_at" in df.columns and "user.created_at" in df.columns:
            user_dt = pd.to_datetime(df["user.created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
            fallback = pd.to_datetime(df["user.created_at"], errors="coerce", utc=True)
            user_dt = user_dt.fillna(fallback)
            age_days = (tweet_dt - user_dt).dt.total_seconds() / (3600 * 24)
            age_days = age_days.where(age_days >= 0, np.nan)
            feat["log1p_account_age_days"] = np.log1p(age_days.fillna(0))

        if "source" in df.columns:
            client = df["source"].map(parse_source_client)
            if source_freq is None:
                source_freq = client.value_counts(normalize=True).to_dict()
            feat["source_freq"] = client.map(source_freq).fillna(0.0).astype(float)

        if source_freq is None:
            source_freq = {}

        return feat, source_freq

    train_feat, source_freq = make_one(train_df, source_freq=None)
    test_feat, _ = make_one(test_df, source_freq=source_freq)

    info = {"source_freq": source_freq}
    return train_feat, test_feat, info


def select_metadata_columns(columns: List[str], mode: str) -> List[str]:
    """Select feature subsets to test whether metadata helps or overfits."""
    if mode == "none":
        return []

    if mode == "notebook":
        return columns

    if mode == "no_quoted":
        return [c for c in columns if "quoted_status" not in c and "quoted_" not in c]

    if mode == "numeric_bool":
        return [c for c in columns if c.startswith("log1p__") or c.startswith("bool__") or c == "source_freq"]

    if mode == "numeric_only":
        return [c for c in columns if c.startswith("log1p__") or c in {"tweet_hour", "tweet_dayofweek", "log1p_account_age_days", "source_freq"}]

    if mode == "presence_textstats":
        prefixes = ("has__",)
        names = {
            "text_len", "text_word_count", "text_hashtag_count", "text_mention_count", "text_url_count",
            "bio_len", "bio_word_count", "tweet_hour", "tweet_dayofweek", "source_freq",
        }
        return [c for c in columns if c.startswith(prefixes) or c in names]

    if mode == "textstats_only":
        names = {
            "text_len", "text_word_count", "text_hashtag_count", "text_mention_count", "text_url_count",
            "bio_len", "bio_word_count",
        }
        return [c for c in columns if c in names]

    if mode == "core":
        # Conservative version: current user features, tweet structure, source/date/text stats.
        keep = []
        for c in columns:
            if "quoted_status" in c:
                continue
            if c.startswith("log1p__user.") or c.startswith("bool__user.") or c.startswith("bool__is_quote_status"):
                keep.append(c)
            elif c.startswith("has__user.") or c.startswith("has__entities.") or c.startswith("has__in_reply"):
                keep.append(c)
            elif c in {
                "text_len", "text_word_count", "text_hashtag_count", "text_mention_count", "text_url_count",
                "bio_len", "bio_word_count", "tweet_hour", "tweet_dayofweek", "log1p_account_age_days", "source_freq",
            }:
                keep.append(c)
        return keep

    raise ValueError(f"Unknown metadata mode: {mode}")


def build_metadata_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mode: str,
    output_dir: Path,
    force_rebuild: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Build and cache metadata for a given mode.
    """
    cache_dir = ensure_dir(output_dir / "metadata_cache")
    meta_path = cache_dir / f"metadata_{mode}.joblib"
    if meta_path.exists() and not force_rebuild:
        obj = joblib.load(meta_path)
        return obj["X_meta_train"], obj["X_meta_test"], obj["preprocess_info"]

    if mode == "none":
        X_meta_train = np.zeros((len(train_df), 0), dtype=np.float32)
        X_meta_test = np.zeros((len(test_df), 0), dtype=np.float32)
        preprocess_info = {"mode": mode, "meta_columns": [], "scaler": None, "source_freq": {}}
        joblib.dump({"X_meta_train": X_meta_train, "X_meta_test": X_meta_test, "preprocess_info": preprocess_info}, meta_path)
        return X_meta_train, X_meta_test, preprocess_info

    train_feat, test_feat, info = build_base_metadata_frame(train_df, test_df)

    # First remove constants on train, like the notebook.
    nunique = train_feat.nunique(dropna=False)
    base_keep = nunique[nunique > 1].index.tolist()

    selected = select_metadata_columns(base_keep, mode)
    train_feat = train_feat.reindex(columns=selected, fill_value=0)
    test_feat = test_feat.reindex(columns=selected, fill_value=0)

    train_feat = train_feat.replace([np.inf, -np.inf], np.nan).fillna(0)
    test_feat = test_feat.replace([np.inf, -np.inf], np.nan).fillna(0)

    if len(selected) == 0:
        X_meta_train = np.zeros((len(train_df), 0), dtype=np.float32)
        X_meta_test = np.zeros((len(test_df), 0), dtype=np.float32)
        scaler = None
    else:
        scaler = StandardScaler()
        X_meta_train = scaler.fit_transform(train_feat).astype(np.float32)
        X_meta_test = scaler.transform(test_feat).astype(np.float32)

    preprocess_info = {
        "mode": mode,
        "meta_columns": selected,
        "source_freq": info.get("source_freq", {}),
        "scaler": scaler,
    }

    joblib.dump({"X_meta_train": X_meta_train, "X_meta_test": X_meta_test, "preprocess_info": preprocess_info}, meta_path)
    print(f"[metadata] mode={mode} dim={X_meta_train.shape[1]} saved to {meta_path}")
    return X_meta_train, X_meta_test, preprocess_info


# ============================================================
# Experiment configs
# ============================================================

@dataclass
class RunConfig:
    run_id: str
    model_name: str = "cardiffnlp/twitter-xlm-roberta-base"
    pair_variant: str = "bio_quoted"
    metadata_mode: str = "notebook"
    pooling: str = "cls"
    max_len: int = 192
    epochs: int = 3
    batch_size: int = 16
    eval_batch_size: int = 32
    lr_encoder: float = 2e-5
    lr_head: float = 1e-3
    dropout: float = 0.20
    meta_hidden: int = 64
    hidden_head: int = 256
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    freeze_encoder_epochs: int = 0
    use_class_weights: bool = True
    seed: int = 42

    # New flexible fusion params
    meta_depth: int = 1
    classifier_depth: int = 1
    fusion_type: str = "concat"  # "concat" or "gated_concat"
    gate_hidden: int = 128

def get_default_runs() -> List[RunConfig]:
    txlmr = "cardiffnlp/twitter-xlm-roberta-base"

    runs = [
        # N -- notebook-faithful first.
        RunConfig("N0_exact_notebook_txlmr_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, eval_batch_size=32, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3, seed=42),
        RunConfig("N1_exact_notebook_txlmr_l128", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=128, batch_size=16, eval_batch_size=32, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3, seed=42),
        RunConfig("N2_exact_notebook_txlmr_l256", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=256, batch_size=16, eval_batch_size=32, lr_encoder=1e-5, lr_head=1e-3, dropout=0.20, epochs=3, seed=42),

        # P -- pooling variants, still with notebook text_pair + metadata.
        RunConfig("P1_txlmr_mean_pair_notebook_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="mean", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("P2_txlmr_clsmean_pair_notebook_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls_mean", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("P3_txlmr_meanmax_pair_notebook_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="mean_max", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),

        # T -- text-pair ablations.
        RunConfig("T1_txlmr_cls_full_only_noaux_l192", txlmr, pair_variant="empty", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("T2_txlmr_cls_bio_only_l192", txlmr, pair_variant="bio_only", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("T3_txlmr_cls_quoted_only_l192", txlmr, pair_variant="quoted_only", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("T4_txlmr_cls_bioquoted_source_l192", txlmr, pair_variant="bio_quoted_source", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("T5_txlmr_cls_rich_aux_l192", txlmr, pair_variant="rich_aux", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),

        # M -- metadata feature ablations.
        RunConfig("M1_txlmr_cls_no_meta_l192", txlmr, pair_variant="bio_quoted", metadata_mode="none", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("M2_txlmr_cls_core_meta_l192", txlmr, pair_variant="bio_quoted", metadata_mode="core", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("M3_txlmr_cls_noquoted_meta_l192", txlmr, pair_variant="bio_quoted", metadata_mode="no_quoted", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("M4_txlmr_cls_numericbool_meta_l192", txlmr, pair_variant="bio_quoted", metadata_mode="numeric_bool", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("M5_txlmr_cls_pres_text_meta_l192", txlmr, pair_variant="bio_quoted", metadata_mode="presence_textstats", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),

        # H -- LR/dropout/freezing.
        RunConfig("H1_txlmr_cls_lr1e5_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=1e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("H2_txlmr_cls_lr3e5_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=3e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("H3_txlmr_cls_head5e4_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=5e-4, dropout=0.20, epochs=3),
        RunConfig("H4_txlmr_cls_drop03_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.30, epochs=3),
        RunConfig("H5_txlmr_cls_freeze1_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, freeze_encoder_epochs=1, epochs=3),

        # D -- alternative encoders.
        RunConfig("D1_xlmroberta_cls_pair_notebook_l192", "xlm-roberta-base", pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("D2_camembert_cls_pair_notebook_l192", "camembert-base", pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3),
        RunConfig("D3_distilbert_cls_pair_notebook_l192", "distilbert-base-multilingual-cased", pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=3e-5, lr_head=1e-3, dropout=0.20, epochs=3),

        # E -- diversity seeds for ensembling around the notebook baseline.
        RunConfig("E1_txlmr_cls_pair_seed123_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3, seed=123),
        RunConfig("E2_txlmr_cls_pair_seed777_l192", txlmr, pair_variant="bio_quoted", metadata_mode="notebook", pooling="cls", max_len=192, batch_size=16, lr_encoder=2e-5, lr_head=1e-3, dropout=0.20, epochs=3, seed=777),
    ]
    return runs


# ============================================================
# Token cache + dataset
# ============================================================

def tokenize_pairs_cached(
    main_texts: List[str],
    aux_texts: List[str],
    tokenizer,
    model_name: str,
    split_name: str,
    pair_variant: str,
    max_len: int,
    cache_dir: Path,
    force_rebuild: bool = False,
    batch_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    ensure_dir(cache_dir)
    h = hashlib.md5()
    h.update(str(len(main_texts)).encode())
    h.update(model_name.encode())
    h.update(pair_variant.encode())
    h.update(str(max_len).encode())
    if len(main_texts) > 0:
        h.update(main_texts[0][:200].encode("utf-8", errors="ignore"))
        h.update(aux_texts[0][:200].encode("utf-8", errors="ignore"))
        h.update(main_texts[-1][:200].encode("utf-8", errors="ignore"))
        h.update(aux_texts[-1][:200].encode("utf-8", errors="ignore"))
    digest = h.hexdigest()[:12]

    cache_path = cache_dir / f"tokpair_{split_name}_{safe_name(model_name)}_{pair_variant}_L{max_len}_{digest}.npz"
    if cache_path.exists() and not force_rebuild:
        data = np.load(cache_path)
        return data["input_ids"], data["attention_mask"]

    print(f"[tokenize] Building {cache_path.name}")
    n = len(main_texts)
    input_ids = np.zeros((n, max_len), dtype=np.int32)
    attention_mask = np.zeros((n, max_len), dtype=np.int8)

    for start in tqdm(range(0, n, batch_size), desc=f"Tokenizing {split_name}/{pair_variant}/L{max_len}"):
        end = min(start + batch_size, n)
        enc = tokenizer(
            main_texts[start:end],
            text_pair=aux_texts[start:end],
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_attention_mask=True,
        )
        input_ids[start:end] = np.asarray(enc["input_ids"], dtype=np.int32)
        attention_mask[start:end] = np.asarray(enc["attention_mask"], dtype=np.int8)

    np.savez_compressed(cache_path, input_ids=input_ids, attention_mask=attention_mask)
    return input_ids, attention_mask


class EncodedTweetPairDataset(Dataset):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        meta: np.ndarray,
        labels: Optional[np.ndarray] = None,
        indices: Optional[np.ndarray] = None,
    ):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.meta = meta
        self.labels = labels
        self.indices = np.arange(len(input_ids)) if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        idx = int(self.indices[i])
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "meta": torch.tensor(self.meta[idx], dtype=torch.float32),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ============================================================
# Model
# ============================================================

class TweetRoleClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        meta_dim: int,
        pooling: str = "cls",
        dropout: float = 0.2,
        meta_hidden: int = 64,
        hidden_head: int = 256,
        num_labels: int = 2,
        local_files_only: bool = True,
        use_safetensors: bool = True,
        meta_depth: int = 1,
        classifier_depth: int = 1,
        fusion_type: str = "concat",
        gate_hidden: int = 128,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
            use_safetensors=use_safetensors,
        )

        encoder_hidden = self.encoder.config.hidden_size
        self.pooling = pooling
        self.fusion_type = fusion_type
        self.meta_dim = int(meta_dim)

        if pooling == "cls":
            text_dim = encoder_hidden
        elif pooling == "mean":
            text_dim = encoder_hidden
        elif pooling == "cls_mean":
            text_dim = 2 * encoder_hidden
        elif pooling == "mean_max":
            text_dim = 2 * encoder_hidden
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        self.text_dim = text_dim

        # -------------------------
        # Metadata branch
        # -------------------------
        if self.meta_dim > 0:
            layers = [
                nn.BatchNorm1d(self.meta_dim),
                nn.Linear(self.meta_dim, meta_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]

            for _ in range(max(0, meta_depth - 1)):
                layers.extend([
                    nn.Linear(meta_hidden, meta_hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ])

            self.meta_net = nn.Sequential(*layers)
            meta_out_dim = meta_hidden
        else:
            self.meta_net = None
            meta_out_dim = 0

        # -------------------------
        # Optional gating
        # -------------------------
        if fusion_type == "concat":
            fusion_dim = text_dim + meta_out_dim
            self.gate_net = None

        elif fusion_type == "gated_concat":
            if self.meta_dim <= 0:
                raise ValueError("gated_concat requires metadata.")

            self.gate_net = nn.Sequential(
                nn.Linear(meta_out_dim, gate_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(gate_hidden, text_dim),
                nn.Sigmoid(),
            )
            fusion_dim = text_dim + meta_out_dim

        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        # -------------------------
        # Classifier head
        # -------------------------
        cls_layers = [
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, hidden_head),
            nn.ReLU(),
            nn.Dropout(dropout),
        ]

        for _ in range(max(0, classifier_depth - 1)):
            cls_layers.extend([
                nn.Linear(hidden_head, hidden_head),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])

        cls_layers.append(nn.Linear(hidden_head, num_labels))
        self.classifier = nn.Sequential(*cls_layers)

    def _pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        cls = last_hidden[:, 0, :]
        if self.pooling == "cls":
            return cls

        mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean = (last_hidden * mask).sum(dim=1) / denom

        if self.pooling == "mean":
            return mean

        if self.pooling == "cls_mean":
            return torch.cat([cls, mean], dim=1)

        if self.pooling == "mean_max":
            masked = last_hidden.masked_fill(mask.eq(0), -1e4)
            max_pool = masked.max(dim=1).values
            return torch.cat([mean, max_pool], dim=1)

        raise ValueError(f"Unknown pooling: {self.pooling}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        meta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_repr = self._pool(outputs.last_hidden_state, attention_mask)

        if self.meta_net is not None and meta is not None and meta.numel() > 0:
            meta_repr = self.meta_net(meta)

            if self.fusion_type == "gated_concat":
                gate = self.gate_net(meta_repr)
                text_repr = text_repr * gate

            x = torch.cat([text_repr, meta_repr], dim=1)
        else:
            x = text_repr

        return self.classifier(x)


# ============================================================
# Training helpers
# ============================================================

def set_encoder_trainable(model: nn.Module, trainable: bool = True) -> None:
    module = model._orig_mod if hasattr(model, "_orig_mod") else model
    for p in module.encoder.parameters():
        p.requires_grad = trainable


def build_optimizer(model: nn.Module, cfg: RunConfig) -> AdamW:
    module = model._orig_mod if hasattr(model, "_orig_mod") else model
    encoder_params = []
    head_params = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            encoder_params.append(param)
        else:
            head_params.append(param)

    return AdamW(
        [
            {"params": encoder_params, "lr": cfg.lr_encoder},
            {"params": head_params, "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )


def compute_class_weights(y_values: np.ndarray) -> torch.Tensor:
    counts = np.bincount(np.asarray(y_values).astype(int), minlength=2)
    total = counts.sum()
    weights = total / (2.0 * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    scheduler,
    criterion,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    scaler: Optional[torch.amp.GradScaler],
    grad_accum_steps: int,
    max_grad_norm: float,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(loader, desc="train", leave=False)

    for step, batch in enumerate(pbar):
        batch = move_batch(batch, device)
        labels = batch["labels"]

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], meta=batch["meta"])
            loss = criterion(logits, labels)
            loss = loss / grad_accum_steps

        if scaler is not None and amp_enabled and amp_dtype == torch.float16:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        should_step = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == len(loader))
        if should_step:
            if scaler is not None and amp_enabled and amp_dtype == torch.float16:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.detach().cpu()) * grad_accum_steps
        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.detach().cpu().numpy())

        pbar.set_postfix(loss=total_loss / (step + 1), acc=accuracy_score(all_labels, all_preds))

    return total_loss / max(1, len(loader)), accuracy_score(all_labels, all_preds)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device: torch.device) -> Dict:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    for batch in tqdm(loader, desc="eval", leave=False):
        batch = move_batch(batch, device)
        labels = batch.get("labels")

        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], meta=batch["meta"])
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = logits.argmax(dim=1)

        if labels is not None:
            loss = criterion(logits, labels) if criterion is not None else None
            if loss is not None:
                total_loss += float(loss.detach().cpu())
            all_labels.extend(labels.detach().cpu().numpy())

        all_preds.extend(preds.detach().cpu().numpy())
        all_probs.extend(probs.detach().cpu().numpy())

    if all_labels:
        acc = accuracy_score(all_labels, all_preds)
        avg_loss = total_loss / max(len(loader), 1) if criterion is not None else None
    else:
        acc = None
        avg_loss = None

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "preds": np.array(all_preds),
        "probs": np.array(all_probs),
        "labels": np.array(all_labels) if all_labels else None,
    }


@torch.no_grad()
def predict_test(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    out = evaluate(model, loader, criterion=None, device=device)
    return out["preds"], out["probs"]


def make_split(X_df: pd.DataFrame, y: np.ndarray, valid_size: float, seed: int, group_split_col: str = "auto") -> Tuple[np.ndarray, np.ndarray]:
    all_idx = np.arange(len(X_df))

    if group_split_col == "auto":
        group_candidates = ["user.id_str", "user.id", "author_id", "author.id", "user_id"]
        group_col = next((c for c in group_candidates if c in X_df.columns), None)
    elif group_split_col:
        group_col = group_split_col if group_split_col in X_df.columns else None
    else:
        group_col = None

    if group_col is not None and X_df[group_col].notna().mean() > 0.8:
        print(f"[split] GroupShuffleSplit using group column: {group_col}")
        splitter = GroupShuffleSplit(n_splits=1, test_size=valid_size, random_state=seed)
        train_idx, val_idx = next(splitter.split(all_idx, y, groups=X_df[group_col].astype(str)))
    else:
        print("[split] stratified train_test_split. No reliable user id column found.")
        train_idx, val_idx = train_test_split(all_idx, test_size=valid_size, random_state=seed, stratify=y)

    return train_idx, val_idx


def make_loaders(
    input_ids_train: np.ndarray,
    attention_train: np.ndarray,
    input_ids_test: np.ndarray,
    attention_test: np.ndarray,
    X_meta_train: np.ndarray,
    X_meta_test: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: Optional[np.ndarray],
    cfg: RunConfig,
    args,
    device: torch.device,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
    pin_memory = (device.type == "cuda")
    train_ds = EncodedTweetPairDataset(input_ids_train, attention_train, X_meta_train, labels=y, indices=train_idx)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )

    val_loader = None
    if val_idx is not None:
        val_ds = EncodedTweetPairDataset(input_ids_train, attention_train, X_meta_train, labels=y, indices=val_idx)
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=(args.num_workers > 0),
            drop_last=False,
        )

    test_ds = EncodedTweetPairDataset(input_ids_test, attention_test, X_meta_test, labels=None, indices=None)
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )

    return train_loader, val_loader, test_loader


def train_model_for_indices(
    cfg: RunConfig,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    y_train_for_weights: np.ndarray,
    meta_dim: int,
    args,
    device: torch.device,
    run_dir: Path,
    phase: str,
) -> Tuple[nn.Module, float, int, Path, List[Dict]]:
    set_seed(cfg.seed)

    model = TweetRoleClassifier(
        model_name=cfg.model_name,
        meta_dim=meta_dim,
        pooling=cfg.pooling,
        dropout=cfg.dropout,
        meta_hidden=cfg.meta_hidden,
        hidden_head=cfg.hidden_head,
        local_files_only=args.local_files_only,
        use_safetensors=True,
        meta_depth=getattr(cfg, "meta_depth", 1),
        classifier_depth=getattr(cfg, "classifier_depth", 1),
        fusion_type=getattr(cfg, "fusion_type", "concat"),
        gate_hidden=getattr(cfg, "gate_hidden", 128),
    ).to(device)

    if args.compile:
        print("[compile] torch.compile enabled")
        model = torch.compile(model)

    if cfg.freeze_encoder_epochs > 0:
        set_encoder_trainable(model, trainable=False)
    else:
        set_encoder_trainable(model, trainable=True)

    if cfg.use_class_weights:
        class_weights = compute_class_weights(y_train_for_weights).to(device)
        print(f"[{phase}] class weights:", class_weights.detach().cpu().numpy())
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model, cfg)

    steps_per_epoch = math.ceil(len(train_loader) / max(args.grad_accum_steps, 1))
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    warmup_steps = int(cfg.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    best_val_acc = -1.0
    best_epoch = 0
    best_model_path = run_dir / ("model.pt" if phase == "main" else f"model_{phase}.pt")
    history = []
    train_log_path = run_dir / ("train_log.csv" if phase == "main" else f"train_log_{phase}.csv")

    for epoch in range(1, cfg.epochs + 1):
        print(f"\n[{phase}] {cfg.run_id} epoch {epoch}/{cfg.epochs}")

        if cfg.freeze_encoder_epochs > 0 and epoch == cfg.freeze_encoder_epochs + 1:
            set_encoder_trainable(model, trainable=True)
            optimizer = build_optimizer(model, cfg)
            scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
            print(f"[{phase}] encoder unfrozen.")

        epoch_start = time.time()
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            scaler=scaler,
            grad_accum_steps=args.grad_accum_steps,
            max_grad_norm=args.max_grad_norm,
        )

        val_loss = np.nan
        val_acc = np.nan
        if val_loader is not None:
            val_out = evaluate(model, val_loader, criterion, device)
            val_loss = val_out["loss"]
            val_acc = val_out["accuracy"]

        elapsed = time.time() - epoch_start
        row = {
            "timestamp": now_str(),
            "run_id": cfg.run_id,
            "phase": phase,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "elapsed_sec": elapsed,
            **asdict(cfg),
        }
        history.append(row)
        append_row_csv(train_log_path, row)
        append_row_csv(Path(args.output_dir) / "epoch_results.csv", row)

        print(
            f"[{phase}] epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss if not pd.isna(val_loss) else 'NA'} "
            f"val_acc={val_acc if not pd.isna(val_acc) else 'NA'} elapsed={elapsed:.1f}s"
        )

        # Save best validation model if validation exists, otherwise save last epoch.
        if val_loader is not None:
            if val_acc > best_val_acc:
                best_val_acc = float(val_acc)
                best_epoch = epoch
                if args.save_models:
                    torch.save({"model_state_dict": (model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()), "config": asdict(cfg), "best_val_acc": best_val_acc, "best_epoch": best_epoch}, best_model_path)
                    print(f"[save] best {phase} -> {best_model_path}")
        else:
            best_val_acc = np.nan
            best_epoch = epoch
            if args.save_models:
                torch.save({"model_state_dict": (model._orig_mod.state_dict() if hasattr(model, "_orig_mod") else model.state_dict()), "config": asdict(cfg), "best_val_acc": best_val_acc, "best_epoch": best_epoch}, best_model_path)

    if val_loader is not None and args.save_models and best_model_path.exists():
        checkpoint = torch.load(best_model_path, map_location=device)
        module = model._orig_mod if hasattr(model, "_orig_mod") else model
        module.load_state_dict(checkpoint["model_state_dict"])
        print(f"[load] best checkpoint: epoch={best_epoch}, val_acc={best_val_acc:.5f}")

    return model, best_val_acc, best_epoch, best_model_path, history


# ============================================================
# Running one experiment
# ============================================================

def run_one_experiment(
    cfg: RunConfig,
    X_train: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    challenge_ids_test: np.ndarray,
    args,
    device: torch.device,
) -> None:
    run_dir = ensure_dir(Path(args.output_dir) / "runs" / cfg.run_id)
    done_path = run_dir / "DONE"
    failed_path = run_dir / "FAILED"

    if args.skip_done and done_path.exists():
        print(f"[skip] {cfg.run_id} already done.")
        return

    if args.only_run and cfg.run_id not in args.only_run:
        return

    print("\n" + "=" * 100)
    print(f"[run] {cfg.run_id}")
    print("=" * 100)
    print(cfg)
    save_json(run_dir / "config.json", asdict(cfg))

    run_start = time.time()
    try:
        set_seed(cfg.seed)

        # Metadata for this run.
        X_meta_train, X_meta_test, preprocess_info = build_metadata_features(
            X_train,
            X_test,
            mode=cfg.metadata_mode,
            output_dir=Path(args.output_dir),
            force_rebuild=args.force_metadata,
        )
        meta_dim = X_meta_train.shape[1]
        joblib.dump(preprocess_info, run_dir / "metadata_preprocess.joblib")
        print(f"[metadata] mode={cfg.metadata_mode}, dim={meta_dim}")

        # Tokenizer and text-pair cache.
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True, local_files_only=args.local_files_only)

        main_train, aux_train = build_main_aux_texts(X_train, pair_variant=cfg.pair_variant)
        main_test, aux_test = build_main_aux_texts(X_test, pair_variant=cfg.pair_variant)

        token_cache_dir = ensure_dir(Path(args.output_dir) / "token_cache")
        train_ids, train_mask = tokenize_pairs_cached(
            main_train,
            aux_train,
            tokenizer,
            cfg.model_name,
            "train",
            cfg.pair_variant,
            cfg.max_len,
            token_cache_dir,
            force_rebuild=args.force_tokenize,
            batch_size=args.tokenize_batch_size,
        )
        test_ids, test_mask = tokenize_pairs_cached(
            main_test,
            aux_test,
            tokenizer,
            cfg.model_name,
            "test",
            cfg.pair_variant,
            cfg.max_len,
            token_cache_dir,
            force_rebuild=args.force_tokenize,
            batch_size=args.tokenize_batch_size,
        )

        # Split logic.
        if args.train_mode in {"split", "split_full"}:
            train_idx, val_idx = make_split(X_train, y, args.val_fraction, cfg.seed, group_split_col=args.group_split_col)
        elif args.train_mode == "full":
            train_idx = np.arange(len(y))
            val_idx = None
        else:
            raise ValueError(f"Unknown train_mode: {args.train_mode}")

        train_loader, val_loader, test_loader = make_loaders(
            train_ids,
            train_mask,
            test_ids,
            test_mask,
            X_meta_train,
            X_meta_test,
            y,
            train_idx,
            val_idx,
            cfg,
            args,
            device,
        )

        # Main training phase.
        model, best_val_acc, best_epoch, model_path, history = train_model_for_indices(
            cfg=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            y_train_for_weights=y[train_idx],
            meta_dim=meta_dim,
            args=args,
            device=device,
            run_dir=run_dir,
            phase="main",
        )

        # Optional final retrain on all data for best_epoch epochs.
        if args.train_mode == "split_full":
            print(f"[split_full] retraining from scratch on full train for best_epoch={best_epoch}")
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            final_cfg = RunConfig(**asdict(cfg))
            final_cfg.epochs = int(best_epoch) if best_epoch and best_epoch > 0 else cfg.epochs

            full_idx = np.arange(len(y))
            full_loader, _, test_loader = make_loaders(
                train_ids,
                train_mask,
                test_ids,
                test_mask,
                X_meta_train,
                X_meta_test,
                y,
                full_idx,
                None,
                final_cfg,
                args,
                device,
            )
            model, _, _, model_path, _ = train_model_for_indices(
                cfg=final_cfg,
                train_loader=full_loader,
                val_loader=None,
                y_train_for_weights=y,
                meta_dim=meta_dim,
                args=args,
                device=device,
                run_dir=run_dir,
                phase="full",
            )

        # Optional validation report after main training.
        if val_loader is not None:
            weights = compute_class_weights(y[train_idx]).to(device) if cfg.use_class_weights else None
            criterion = nn.CrossEntropyLoss(weight=weights) if weights is not None else nn.CrossEntropyLoss()
            val_out = evaluate(model, val_loader, criterion, device)
            report_path = run_dir / "validation_report.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(f"Validation accuracy: {val_out['accuracy']}\n\n")
                f.write("Confusion matrix:\n")
                f.write(str(confusion_matrix(val_out["labels"], val_out["preds"])))
                f.write("\n\nClassification report:\n")
                f.write(classification_report(val_out["labels"], val_out["preds"], digits=4))
            print(f"[validation] accuracy={val_out['accuracy']:.5f}, report={report_path}")

        # Test prediction.
        test_preds, test_probs = predict_test(model, test_loader, device)
        prob_df = pd.DataFrame({
            "ID": challenge_ids_test,
            "proba_1": test_probs,
            "proba_0": 1.0 - test_probs,
            "Prediction": test_preds.astype(int),
        })
        prob_path = run_dir / "probabilities.csv"
        sub_path = run_dir / "submission.csv"
        prob_df.to_csv(prob_path, index=False)
        prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)

        total_elapsed = time.time() - run_start
        final_row = {
            "timestamp": now_str(),
            "run_id": cfg.run_id,
            "status": "OK",
            "submission_file": str(sub_path),
            "probabilities_file": str(prob_path),
            "model_file": str(model_path) if args.save_models else "",
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "total_elapsed_sec": total_elapsed,
            "metadata_dim": meta_dim,
            "metadata_columns": len(preprocess_info.get("meta_columns", [])),
            "train_mode": args.train_mode,
            "manual_kaggle_score": "",
            **asdict(cfg),
        }
        append_row_csv(Path(args.output_dir) / "global_results.csv", final_row)

        if args.call_utils_log:
            try:
                from utilsProjet import log_experiment
                log_experiment(
                    submission_filename=str(sub_path),
                    model_description=json.dumps(asdict(cfg), ensure_ascii=False),
                    cv_accuracy=float(best_val_acc) if not pd.isna(best_val_acc) else np.nan,
                    results_csv=str(Path(args.output_dir) / "utilsProjet_model_results.csv"),
                    model=model,
                    save_model=False,
                    model_type="pytorch",
                    extra_save_data={"config": asdict(cfg), "probabilities_file": str(prob_path)},
                )
            except Exception as e:
                print(f"[warning] utilsProjet.log_experiment failed: {e}")

        done_path.write_text(f"done at {now_str()}\n", encoding="utf-8")
        if failed_path.exists():
            failed_path.unlink()

        print(f"[done] {cfg.run_id}")
        print(f"[submission] {sub_path}")
        print(f"[probabilities] {prob_path}")

    except Exception as e:
        err = traceback.format_exc()
        failed_path.write_text(err, encoding="utf-8")
        append_row_csv(
            Path(args.output_dir) / "global_results.csv",
            {
                "timestamp": now_str(),
                "run_id": cfg.run_id,
                "status": "FAILED",
                "error": repr(e),
                "traceback_file": str(failed_path),
                **asdict(cfg),
            },
        )
        print(f"[FAILED] {cfg.run_id}")
        print(err)
        if not args.continue_on_error:
            raise

    finally:
        try:
            del model
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# CLI / main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs_notebook_sweep")

    parser.add_argument("--x-train", type=str, default=None)
    parser.add_argument("--y-train", type=str, default=None)
    parser.add_argument("--x-test", type=str, default=None)

    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tokenize-batch-size", type=int, default=4096)

    parser.add_argument("--train-mode", type=str, default="split", choices=["split", "full", "split_full"])
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--group-split-col", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)

    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force-tokenize", action="store_true")
    parser.add_argument("--force-metadata", action="store_true")
    parser.add_argument("--skip-done", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--call-utils-log", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--only-run", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    ensure_dir(output_dir / "runs")
    ensure_dir(output_dir / "token_cache")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    if device.type == "cuda":
        print(f"[gpu] {torch.cuda.get_device_name(0)}")
        print(f"[torch] {torch.__version__}, cuda={torch.version.cuda}")

    data_dir = Path(args.data_dir)
    x_train_path = Path(args.x_train) if args.x_train else data_dir / "X_train.csv"
    y_train_path = Path(args.y_train) if args.y_train else data_dir / "y_train.csv"
    x_test_path = Path(args.x_test) if args.x_test else data_dir / "X_kaggle.csv"

    print(f"[load] {x_train_path}")
    X_train = pd.read_csv(x_train_path, low_memory=False).reset_index(drop=True)
    print(f"[load] {y_train_path}")
    y_df = pd.read_csv(y_train_path, low_memory=False)
    print(f"[load] {x_test_path}")
    X_test = pd.read_csv(x_test_path, low_memory=False).reset_index(drop=True)

    label_col = find_label_column(y_df)
    print("[labels] column:", label_col)

    if "challenge_id" in y_df.columns and "challenge_id" in X_train.columns:
        tmp = X_train[["challenge_id"]].merge(y_df[["challenge_id", label_col]], on="challenge_id", how="left")
        y = tmp[label_col].astype(int).values
    else:
        y = y_df[label_col].astype(int).values

    if len(y) != len(X_train):
        raise ValueError(f"len(y)={len(y)} but len(X_train)={len(X_train)}")

    if "challenge_id" in X_test.columns:
        challenge_ids_test = X_test["challenge_id"].values
    elif "ID" in X_test.columns:
        challenge_ids_test = X_test["ID"].values
    else:
        raise ValueError("X_kaggle.csv must contain challenge_id or ID.")

    print(f"[data] X_train={X_train.shape}, y={y.shape}, X_test={X_test.shape}")
    print(f"[labels] mean={y.mean():.4f}, counts={dict(pd.Series(y).value_counts().sort_index())}")

    # Precompute notebook text columns once for metadata feature construction.
    X_train = add_notebook_text_columns(X_train)
    X_test = add_notebook_text_columns(X_test)

    runs = get_default_runs()
    if args.only_run is not None:
        requested = set(args.only_run)
        available = {r.run_id for r in runs}
        missing = sorted(requested - available)
        if missing:
            print(f"[warning] --only-run not found in configured runs: {missing}")
        runs = [r for r in runs if r.run_id in requested]

    save_json(output_dir / "all_run_configs.json", {"runs": [asdict(r) for r in runs]})
    print(f"[runs] {len(runs)} configured")
    if args.only_run:
        print("[runs] only:", args.only_run)

    global_start = time.time()
    for i, cfg in enumerate(runs, start=1):
        print(f"\n########## RUN {i}/{len(runs)}: {cfg.run_id} ##########")
        run_one_experiment(
            cfg=cfg,
            X_train=X_train,
            y=y,
            X_test=X_test,
            challenge_ids_test=challenge_ids_test,
            args=args,
            device=device,
        )

    print("\nAll requested runs finished.")
    print(f"Total elapsed: {(time.time() - global_start)/3600:.2f} h")
    print(f"Global results: {output_dir / 'global_results.csv'}")


if __name__ == "__main__":
    main()

