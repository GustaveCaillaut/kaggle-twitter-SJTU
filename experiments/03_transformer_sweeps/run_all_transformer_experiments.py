#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_all_transformer_experiments.py

Autonomous script for the Twitter Influencer/Observer Kaggle challenge.

Expected files:
    data/X_train.csv
    data/y_train.csv
    data/X_kaggle.csv

Main outputs:
    outputs_cluster/
        global_results.csv
        metadata_preprocess.json
        metadata_train.npy
        metadata_test.npy
        token_cache/
        runs/
            A1_txlmr_cls_meta_full_l128/
                config.json
                train_log.csv
                model.pt
                probabilities.csv
                submission.csv
                DONE

Typical cluster launch:
    python run_all_transformer_experiments.py --data-dir data --output-dir outputs_cluster --num-workers 2 --batch-size 32 --train-mode full

If you want a local validation instead:
    python run_all_transformer_experiments.py --train-mode split --val-fraction 0.15 --num-workers 2

By default, models are loaded from the local Hugging Face cache:
    local_files_only=True
So run prepare_cluster.py before this script.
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
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


# ============================================================
# General utilities
# ============================================================

def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def safe_model_id(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_name)


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def append_row_csv(path: Path | str, row: Dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df = pd.DataFrame([row])
    if path.exists():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


def save_json(path: Path | str, obj: Dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: Path | str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def coalesce_text(df: pd.DataFrame, columns: List[str]) -> pd.Series:
    """Return the first non-empty string among columns, row-wise."""
    out = pd.Series([""] * len(df), index=df.index, dtype="object")
    for col in columns:
        if col in df.columns:
            s = df[col].fillna("").astype(str)
            mask = out.str.len().eq(0) & s.str.len().gt(0) & s.ne("nan")
            out.loc[mask] = s.loc[mask]
    return out.fillna("").astype(str)


def clean_source_value(x) -> str:
    """Twitter 'source' is often an HTML <a> tag. Extract a readable label."""
    if pd.isna(x):
        return ""
    s = str(x)
    s = html.unescape(s)
    # Extract content from <a ...>Twitter for iPhone</a>
    m = re.search(r">(.*?)</a>", s)
    if m:
        s = m.group(1)
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s.lower() == "nan":
        return ""
    return s


def clean_short_text(x) -> str:
    if pd.isna(x):
        return ""
    s = html.unescape(str(x))
    s = re.sub(r"\s+", " ", s).strip()
    if s.lower() == "nan":
        return ""
    return s


def parse_bool_series(s: pd.Series) -> pd.Series:
    """Robust conversion of bool-ish Twitter columns to 0/1 floats."""
    if s.dtype == bool:
        return s.astype("float32")
    x = s.fillna(False)
    if np.issubdtype(x.dtype, np.number):
        return (pd.to_numeric(x, errors="coerce").fillna(0) != 0).astype("float32")

    text = x.astype(str).str.strip().str.lower()
    true_values = {"true", "1", "t", "yes", "y"}
    return text.isin(true_values).astype("float32")


# ============================================================
# Experiment configs
# ============================================================

@dataclass
class RunConfig:
    run_id: str
    model_name: str
    pooling: str = "mean"          # cls, mean, cls_mean, max, mean_max
    text_variant: str = "full"     # full, full_desc, full_quoted, full_desc_quoted, rich, full_source_lang
    use_meta: bool = True
    max_length: int = 128
    lr: float = 2e-5
    head_lr: Optional[float] = None
    dropout: float = 0.2
    meta_hidden: int = 64
    hidden_head: int = 256
    epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    seed: int = 42


def get_default_runs() -> List[RunConfig]:
    txlmr = "cardiffnlp/twitter-xlm-roberta-base"

    runs = [
        # A -- main baseline variants
        RunConfig("A1_txlmr_cls_meta_full_l128", txlmr, pooling="cls", use_meta=True, text_variant="full", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("A2_txlmr_cls_meta_full_l192", txlmr, pooling="cls", use_meta=True, text_variant="full", max_length=192, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("A3_txlmr_mean_meta_full_l128", txlmr, pooling="mean", use_meta=True, text_variant="full", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("A4_txlmr_mean_meta_full_l192", txlmr, pooling="mean", use_meta=True, text_variant="full", max_length=192, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("A5_txlmr_clsmean_meta_full_l128", txlmr, pooling="cls_mean", use_meta=True, text_variant="full", max_length=128, lr=2e-5, dropout=0.2, epochs=3),

        # B -- LR and dropout
        RunConfig("B1_txlmr_mean_meta_full_lr1e5", txlmr, pooling="mean", use_meta=True, text_variant="full", max_length=128, lr=1e-5, dropout=0.2, epochs=3),
        RunConfig("B2_txlmr_mean_meta_full_lr3e5", txlmr, pooling="mean", use_meta=True, text_variant="full", max_length=128, lr=3e-5, dropout=0.2, epochs=3),
        RunConfig("B3_txlmr_mean_meta_full_drop01", txlmr, pooling="mean", use_meta=True, text_variant="full", max_length=128, lr=2e-5, dropout=0.1, epochs=3),
        RunConfig("B4_txlmr_mean_meta_full_drop03", txlmr, pooling="mean", use_meta=True, text_variant="full", max_length=128, lr=2e-5, dropout=0.3, epochs=3),
        RunConfig("B5_txlmr_mean_meta_full_drop04", txlmr, pooling="mean", use_meta=True, text_variant="full", max_length=128, lr=2e-5, dropout=0.4, epochs=3),

        # C -- ablations and richer text variants
        RunConfig("C1_txlmr_mean_textonly_full_l128", txlmr, pooling="mean", use_meta=False, text_variant="full", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("C2_txlmr_mean_meta_desc_l128", txlmr, pooling="mean", use_meta=True, text_variant="full_desc", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("C3_txlmr_mean_meta_quoted_l128", txlmr, pooling="mean", use_meta=True, text_variant="full_quoted", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("C4_txlmr_mean_meta_descquoted_l128", txlmr, pooling="mean", use_meta=True, text_variant="full_desc_quoted", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("C5_txlmr_mean_meta_rich_l128", txlmr, pooling="mean", use_meta=True, text_variant="rich", max_length=128, lr=2e-5, dropout=0.2, epochs=3),

        # D -- alternative encoders
        RunConfig("D1_camembert_mean_meta_rich_l128", "camembert-base", pooling="mean", use_meta=True, text_variant="rich", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("D2_camembert_cls_meta_rich_l128", "camembert-base", pooling="cls", use_meta=True, text_variant="rich", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("D3_distilbert_mean_meta_rich_l128", "distilbert-base-multilingual-cased", pooling="mean", use_meta=True, text_variant="rich", max_length=128, lr=3e-5, dropout=0.2, epochs=3),
        RunConfig("D4_xlmroberta_mean_meta_rich_l128", "xlm-roberta-base", pooling="mean", use_meta=True, text_variant="rich", max_length=128, lr=2e-5, dropout=0.2, epochs=3),
        RunConfig("D5_txlmr_mean_meta_rich_l256", txlmr, pooling="mean", use_meta=True, text_variant="rich", max_length=256, lr=1e-5, dropout=0.2, epochs=3),

        # E -- stronger / diversity runs for ensembling
        RunConfig("E1_txlmr_mean_meta_descquoted_l192", txlmr, pooling="mean", use_meta=True, text_variant="full_desc_quoted", max_length=192, lr=2e-5, dropout=0.2, epochs=3, seed=42),
        RunConfig("E2_txlmr_mean_meta_descquoted_seed123", txlmr, pooling="mean", use_meta=True, text_variant="full_desc_quoted", max_length=128, lr=2e-5, dropout=0.2, epochs=3, seed=123),
        RunConfig("E3_txlmr_mean_meta_descquoted_seed777", txlmr, pooling="mean", use_meta=True, text_variant="full_desc_quoted", max_length=128, lr=2e-5, dropout=0.2, epochs=3, seed=777),
        RunConfig("E4_txlmr_mean_meta_rich_l192_lr1e5_drop03", txlmr, pooling="mean", use_meta=True, text_variant="rich", max_length=192, lr=1e-5, dropout=0.3, epochs=3, seed=42),
        RunConfig("E5_txlmr_meanmax_meta_rich_l128", txlmr, pooling="mean_max", use_meta=True, text_variant="rich", max_length=128, lr=2e-5, dropout=0.2, epochs=3, seed=42),
    ]
    return runs


# ============================================================
# Text construction
# ============================================================

def build_model_texts(df: pd.DataFrame, variant: str, sep_token: str = "[SEP]") -> List[str]:
    """Build the text input sent to the Transformer."""
    full_text = coalesce_text(df, ["full_text", "extended_tweet.full_text", "text"])
    desc = coalesce_text(df, ["user.description"])
    quoted = coalesce_text(df, ["quoted_status.extended_tweet.full_text", "quoted_status.text"])
    source = pd.Series([""] * len(df), index=df.index, dtype="object")
    if "source" in df.columns:
        source = df["source"].map(clean_source_value).fillna("").astype(str)

    lang = coalesce_text(df, ["lang"])
    user_lang = coalesce_text(df, ["user.lang"])
    location = coalesce_text(df, ["user.location"])

    sep = f" {sep_token} "

    if variant == "full":
        text = full_text
    elif variant == "full_desc":
        text = "TWEET: " + full_text + sep + "BIO: " + desc
    elif variant == "full_quoted":
        text = "TWEET: " + full_text + sep + "QUOTED: " + quoted
    elif variant == "full_desc_quoted":
        text = "TWEET: " + full_text + sep + "BIO: " + desc + sep + "QUOTED: " + quoted
    elif variant == "full_source_lang":
        text = "TWEET: " + full_text + sep + "SOURCE: " + source + sep + "LANG: " + lang
    elif variant == "rich":
        text = (
            "TWEET: " + full_text
            + sep + "BIO: " + desc
            + sep + "QUOTED: " + quoted
            + sep + "SOURCE: " + source
            + sep + "LANG: " + lang
            + sep + "USER_LANG: " + user_lang
            + sep + "LOCATION: " + location
        )
    else:
        raise ValueError(f"Unknown text_variant: {variant}")

    text = text.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return text.tolist()


# ============================================================
# Metadata preprocessing
# ============================================================

class MetadataPreprocessor:
    """
    Hand-crafted Twitter metadata features.

    Continuous features are standardized using train statistics.
    Binary/categorical one-hot features remain 0/1.
    """

    NUMERIC_COUNT_COLS = [
        # Current tweet counts. Often all zero, but harmless if informative.
        "retweet_count",
        "favorite_count",
        "quote_count",
        "reply_count",

        # User counts visible in the flattened data.
        "user.listed_count",
        "user.favourites_count",
        "user.statuses_count",

        # Quoted tweet counts.
        "quoted_status.retweet_count",
        "quoted_status.favorite_count",
        "quoted_status.quote_count",
        "quoted_status.reply_count",

        # Quoted user social counts.
        "quoted_status.user.followers_count",
        "quoted_status.user.friends_count",
        "quoted_status.user.listed_count",
        "quoted_status.user.favourites_count",
        "quoted_status.user.statuses_count",
    ]

    BOOL_COLS = [
        "retweeted",
        "favorited",
        "is_quote_status",
        "possibly_sensitive",
        "truncated",

        "user.geo_enabled",
        "user.default_profile",
        "user.default_profile_image",
        "user.is_translator",
        "user.protected",
        "user.contributors_enabled",
        "user.profile_background_tile",
        "user.profile_use_background_image",

        "quoted_status.retweeted",
        "quoted_status.favorited",
        "quoted_status.is_quote_status",
        "quoted_status.possibly_sensitive",
        "quoted_status.truncated",
        "quoted_status.user.verified",
        "quoted_status.user.geo_enabled",
        "quoted_status.user.default_profile",
        "quoted_status.user.default_profile_image",
        "quoted_status.user.protected",
        "quoted_status.user.is_translator",
    ]

    PRESENCE_COLS = [
        "user.description",
        "user.location",
        "user.url",
        "user.profile_banner_url",
        "geo",
        "coordinates",
        "place",
        "entities.urls",
        "entities.hashtags",
        "entities.user_mentions",
        "entities.media",
        "extended_entities.media",
        "extended_tweet.full_text",
        "quoted_status",
        "quoted_status.text",
        "quoted_status.extended_tweet.full_text",
        "quoted_status.user.description",
        "quoted_status.user.location",
        "quoted_status.user.url",
        "quoted_status_permalink.expanded",
        "quoted_status.entities.urls",
        "quoted_status.entities.hashtags",
        "quoted_status.entities.user_mentions",
        "quoted_status.extended_entities.media",
    ]

    CATEGORICAL_COLS = [
        "source",
        "lang",
        "user.lang",
        "quoted_status.source",
        "quoted_status.lang",
        "quoted_status.user.lang",
    ]

    def __init__(self, top_k_categories: int = 20):
        self.top_k_categories = top_k_categories
        self.category_maps: Dict[str, List[str]] = {}
        self.continuous_cols: List[str] = []
        self.binary_cols: List[str] = []
        self.output_columns: List[str] = []
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}

    def _numeric_col(self, df: pd.DataFrame, col: str) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
        return pd.Series(np.nan, index=df.index, dtype="float32")

    def _text_col(self, df: pd.DataFrame, col: str) -> pd.Series:
        if col in df.columns:
            return df[col].fillna("").astype(str)
        return pd.Series([""] * len(df), index=df.index, dtype="object")

    def _build_base_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        cont = pd.DataFrame(index=df.index)
        binary = pd.DataFrame(index=df.index)
        cats = pd.DataFrame(index=df.index)

        # Log-transformed count features.
        for col in self.NUMERIC_COUNT_COLS:
            x = self._numeric_col(df, col).fillna(0).clip(lower=0)
            cont[f"log1p__{col}"] = np.log1p(x).astype("float32")

        # Booleans.
        for col in self.BOOL_COLS:
            if col in df.columns:
                binary[f"bool__{col}"] = parse_bool_series(df[col])
            else:
                binary[f"bool__{col}"] = 0.0

        # Presence of sparse fields.
        for col in self.PRESENCE_COLS:
            s = self._text_col(df, col)
            binary[f"has__{col}"] = (s.str.len().gt(0) & s.str.lower().ne("nan")).astype("float32")

        # Text-derived statistics.
        full_text = coalesce_text(df, ["full_text", "extended_tweet.full_text", "text"])
        desc = coalesce_text(df, ["user.description"])
        quoted = coalesce_text(df, ["quoted_status.extended_tweet.full_text", "quoted_status.text"])

        for name, s in [
            ("tweet", full_text),
            ("user_desc", desc),
            ("quoted_text", quoted),
        ]:
            s = s.fillna("").astype(str)
            lengths = s.str.len().astype("float32")
            cont[f"len__{name}"] = np.log1p(lengths)
            cont[f"count_hash__{name}"] = np.log1p(s.str.count("#").astype("float32"))
            cont[f"count_mention__{name}"] = np.log1p(s.str.count("@").astype("float32"))
            cont[f"count_url__{name}"] = np.log1p(s.str.count(r"http|www\.").astype("float32"))
            cont[f"count_exclaim__{name}"] = np.log1p(s.str.count("!").astype("float32"))
            cont[f"count_question__{name}"] = np.log1p(s.str.count(r"\?").astype("float32"))

            # Approximate uppercase ratio.
            alpha_count = s.str.count(r"[A-Za-zÀ-ÖØ-öø-ÿ]").astype("float32")
            upper_count = s.str.count(r"[A-ZÀ-Ö]").astype("float32")
            cont[f"ratio_upper__{name}"] = (upper_count / alpha_count.clip(lower=1)).astype("float32")

        # Dates.
        # Twitter date format is usually "Tue Mar 20 08:57:17 +0000 2018".
        if "created_at" in df.columns:
            tweet_dt = pd.to_datetime(df["created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
            fallback = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
            tweet_dt = tweet_dt.fillna(fallback)
        else:
            tweet_dt = pd.Series(pd.NaT, index=df.index)

        if "user.created_at" in df.columns:
            user_dt = pd.to_datetime(df["user.created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
            fallback = pd.to_datetime(df["user.created_at"], errors="coerce", utc=True)
            user_dt = user_dt.fillna(fallback)
        else:
            user_dt = pd.Series(pd.NaT, index=df.index)

        # Account age at tweet time.
        age_days = (tweet_dt - user_dt).dt.total_seconds() / (3600 * 24)
        cont["date__account_age_days_log1p"] = np.log1p(pd.Series(age_days).clip(lower=0)).astype("float32")

        # Tweet time features. Missing values become NaN, then standardized/fill by mean.
        cont["date__tweet_hour"] = tweet_dt.dt.hour.astype("float32")
        cont["date__tweet_dayofweek"] = tweet_dt.dt.dayofweek.astype("float32")
        cont["date__tweet_month"] = tweet_dt.dt.month.astype("float32")
        cont["date__tweet_year"] = tweet_dt.dt.year.astype("float32")

        binary["date__has_created_at"] = tweet_dt.notna().astype("float32")
        binary["date__has_user_created_at"] = user_dt.notna().astype("float32")

        # Categoricals.
        for col in self.CATEGORICAL_COLS:
            if col in df.columns:
                if "source" in col:
                    cats[col] = df[col].map(clean_source_value).fillna("").astype(str)
                else:
                    cats[col] = df[col].map(clean_short_text).fillna("").astype(str)
            else:
                cats[col] = ""

        return cont, binary, cats

    def fit(self, df: pd.DataFrame) -> "MetadataPreprocessor":
        cont, binary, cats = self._build_base_features(df)
        self.continuous_cols = list(cont.columns)
        self.binary_cols = list(binary.columns)

        # Fit category maps.
        self.category_maps = {}
        for col in self.CATEGORICAL_COLS:
            values = cats[col].replace("", np.nan).dropna()
            top = values.value_counts().head(self.top_k_categories).index.tolist()
            self.category_maps[col] = [str(x) for x in top]

        # Fit continuous means/stds.
        self.means = {}
        self.stds = {}
        for col in self.continuous_cols:
            x = pd.to_numeric(cont[col], errors="coerce")
            mean = float(x.mean()) if not np.isnan(x.mean()) else 0.0
            std = float(x.std()) if not np.isnan(x.std()) and x.std() > 1e-8 else 1.0
            self.means[col] = mean
            self.stds[col] = std

        # Determine final output columns.
        cat_cols = []
        for col, cats_list in self.category_maps.items():
            prefix = f"cat__{col}="
            cat_cols.extend([prefix + c for c in cats_list])
            cat_cols.append(prefix + "__OTHER__")

        self.output_columns = self.continuous_cols + self.binary_cols + cat_cols
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        cont, binary, cats = self._build_base_features(df)
        parts = []

        # Standardized continuous.
        cont_out = pd.DataFrame(index=df.index)
        for col in self.continuous_cols:
            x = pd.to_numeric(cont.get(col, pd.Series(np.nan, index=df.index)), errors="coerce")
            mean = self.means.get(col, 0.0)
            std = self.stds.get(col, 1.0)
            cont_out[col] = ((x.fillna(mean) - mean) / std).astype("float32")
        parts.append(cont_out)

        # Binary.
        bin_out = pd.DataFrame(index=df.index)
        for col in self.binary_cols:
            if col in binary:
                bin_out[col] = binary[col].fillna(0).astype("float32")
            else:
                bin_out[col] = 0.0
        parts.append(bin_out)

        # One-hot categoricals.
        cat_out = pd.DataFrame(index=df.index)
        for col, cats_list in self.category_maps.items():
            values = cats[col].fillna("").astype(str) if col in cats else pd.Series([""] * len(df), index=df.index)
            prefix = f"cat__{col}="
            is_known_any = pd.Series(False, index=df.index)
            for c in cats_list:
                name = prefix + c
                mask = values.eq(c)
                cat_out[name] = mask.astype("float32")
                is_known_any = is_known_any | mask
            cat_out[prefix + "__OTHER__"] = ((values.str.len().gt(0)) & (~is_known_any)).astype("float32")
        parts.append(cat_out)

        out = pd.concat(parts, axis=1)

        # Align exactly to self.output_columns.
        for col in self.output_columns:
            if col not in out.columns:
                out[col] = 0.0
        out = out[self.output_columns].astype("float32")
        return out.values

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        self.fit(df)
        return self.transform(df)

    def to_dict(self) -> Dict:
        return {
            "top_k_categories": self.top_k_categories,
            "category_maps": self.category_maps,
            "continuous_cols": self.continuous_cols,
            "binary_cols": self.binary_cols,
            "output_columns": self.output_columns,
            "means": self.means,
            "stds": self.stds,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "MetadataPreprocessor":
        obj = cls(top_k_categories=d["top_k_categories"])
        obj.category_maps = d["category_maps"]
        obj.continuous_cols = d["continuous_cols"]
        obj.binary_cols = d["binary_cols"]
        obj.output_columns = d["output_columns"]
        obj.means = d["means"]
        obj.stds = d["stds"]
        return obj


def load_or_build_metadata(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    output_dir: Path,
    force_rebuild: bool = False,
) -> Tuple[np.ndarray, np.ndarray, MetadataPreprocessor]:
    meta_json = output_dir / "metadata_preprocess.json"
    train_npy = output_dir / "metadata_train.npy"
    test_npy = output_dir / "metadata_test.npy"

    if (not force_rebuild) and meta_json.exists() and train_npy.exists() and test_npy.exists():
        print(f"[metadata] Loading cached metadata from {output_dir}")
        pre = MetadataPreprocessor.from_dict(load_json(meta_json))
        X_meta_train = np.load(train_npy)
        X_meta_test = np.load(test_npy)
        return X_meta_train, X_meta_test, pre

    print("[metadata] Building metadata features...")
    pre = MetadataPreprocessor(top_k_categories=20)
    X_meta_train = pre.fit_transform(X_train)
    X_meta_test = pre.transform(X_test)

    np.save(train_npy, X_meta_train)
    np.save(test_npy, X_meta_test)
    save_json(meta_json, pre.to_dict())

    print(f"[metadata] train shape: {X_meta_train.shape}")
    print(f"[metadata] test shape : {X_meta_test.shape}")
    print(f"[metadata] saved to {output_dir}")
    return X_meta_train, X_meta_test, pre


# ============================================================
# Tokenization cache
# ============================================================

def tokenize_texts_cached(
    texts: List[str],
    tokenizer,
    model_name: str,
    split_name: str,
    text_variant: str,
    max_length: int,
    cache_dir: Path,
    force_rebuild: bool = False,
    batch_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    ensure_dir(cache_dir)
    model_id = safe_model_id(model_name)
    # Cache key based on model + variant + length + number of examples + first/last text hash.
    h = hashlib.md5()
    h.update(str(len(texts)).encode())
    if len(texts) > 0:
        h.update(texts[0][:200].encode("utf-8", errors="ignore"))
        h.update(texts[-1][:200].encode("utf-8", errors="ignore"))
    digest = h.hexdigest()[:10]

    cache_path = cache_dir / f"tok_{split_name}_{model_id}_{text_variant}_L{max_length}_{digest}.npz"

    if cache_path.exists() and not force_rebuild:
        data = np.load(cache_path)
        return data["input_ids"], data["attention_mask"]

    print(f"[tokenize] Building cache: {cache_path.name}")
    n = len(texts)
    input_ids_all = np.zeros((n, max_length), dtype=np.int32)
    attention_all = np.zeros((n, max_length), dtype=np.int8)

    for start in tqdm(range(0, n, batch_size), desc=f"Tokenizing {split_name}/{text_variant}/L{max_length}"):
        end = min(start + batch_size, n)
        enc = tokenizer(
            texts[start:end],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
        )
        input_ids_all[start:end] = np.asarray(enc["input_ids"], dtype=np.int32)
        attention_all[start:end] = np.asarray(enc["attention_mask"], dtype=np.int8)

    np.savez_compressed(cache_path, input_ids=input_ids_all, attention_mask=attention_all)
    return input_ids_all, attention_all


# ============================================================
# Dataset
# ============================================================

class EncodedTweetDataset(Dataset):
    def __init__(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        meta: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        indices: Optional[np.ndarray] = None,
        use_meta: bool = True,
    ):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.meta = meta
        self.labels = labels
        self.indices = np.arange(len(input_ids)) if indices is None else indices
        self.use_meta = use_meta

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        idx = self.indices[i]
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }
        if self.use_meta and self.meta is not None:
            item["meta"] = torch.tensor(self.meta[idx], dtype=torch.float32)
        else:
            item["meta"] = torch.empty(0, dtype=torch.float32)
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
        pooling: str = "mean",
        dropout: float = 0.2,
        meta_hidden: int = 64,
        hidden_head: int = 256,
        num_labels: int = 2,
        local_files_only: bool = True,
        use_safetensors: bool = True,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
            use_safetensors=use_safetensors,
        )
        encoder_hidden = self.encoder.config.hidden_size

        self.pooling = pooling
        if pooling == "cls":
            text_dim = encoder_hidden
        elif pooling == "mean":
            text_dim = encoder_hidden
        elif pooling == "max":
            text_dim = encoder_hidden
        elif pooling == "cls_mean":
            text_dim = encoder_hidden * 2
        elif pooling == "mean_max":
            text_dim = encoder_hidden * 2
        else:
            raise ValueError(f"Unknown pooling: {pooling}")

        self.meta_dim = int(meta_dim)
        if self.meta_dim > 0:
            self.meta_net = nn.Sequential(
                nn.BatchNorm1d(self.meta_dim),
                nn.Linear(self.meta_dim, meta_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            fusion_dim = text_dim + meta_hidden
        else:
            self.meta_net = None
            fusion_dim = text_dim

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, hidden_head),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_head, num_labels),
        )

    def _pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        cls = last_hidden[:, 0, :]

        mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean = (last_hidden * mask).sum(dim=1) / denom

        # Masked max.
        masked_hidden = last_hidden.masked_fill(mask.eq(0), -1e4)
        max_pool = masked_hidden.max(dim=1).values

        if self.pooling == "cls":
            return cls
        if self.pooling == "mean":
            return mean
        if self.pooling == "max":
            return max_pool
        if self.pooling == "cls_mean":
            return torch.cat([cls, mean], dim=1)
        if self.pooling == "mean_max":
            return torch.cat([mean, max_pool], dim=1)
        raise ValueError(f"Unknown pooling: {self.pooling}")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, meta: Optional[torch.Tensor] = None) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_repr = self._pool(outputs.last_hidden_state, attention_mask)

        if self.meta_net is not None and meta is not None and meta.numel() > 0:
            meta_repr = self.meta_net(meta)
            x = torch.cat([text_repr, meta_repr], dim=1)
        else:
            x = text_repr

        return self.classifier(x)


# ============================================================
# Training / inference
# ============================================================

def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True)
    return out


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
    max_grad_norm: float = 1.0,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        batch = move_batch_to_device(batch, device)
        labels = batch["labels"]

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(batch["input_ids"], batch["attention_mask"], batch.get("meta"))
            loss = criterion(logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        scheduler.step()

        bs = labels.size(0)
        total_loss += float(loss.detach().cpu()) * bs
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_seen += bs

        pbar.set_postfix(loss=total_loss / max(total_seen, 1), acc=total_correct / max(total_seen, 1))

    return total_loss / total_seen, total_correct / total_seen


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0

    for batch in tqdm(loader, desc="eval", leave=False):
        batch = move_batch_to_device(batch, device)
        labels = batch["labels"]

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(batch["input_ids"], batch["attention_mask"], batch.get("meta"))
            loss = criterion(logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.detach().cpu()) * bs
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_seen += bs

    return total_loss / total_seen, total_correct / total_seen


@torch.no_grad()
def predict_proba(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    model.eval()
    probs = []

    for batch in tqdm(loader, desc="predict", leave=False):
        batch = move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = model(batch["input_ids"], batch["attention_mask"], batch.get("meta"))
            p = torch.softmax(logits, dim=1)[:, 1]
        probs.append(p.detach().float().cpu().numpy())

    return np.concatenate(probs)


def make_splits(
    X_train: pd.DataFrame,
    y: np.ndarray,
    args,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    n = len(y)

    if args.train_mode == "full":
        return np.arange(n), None

    # Split mode.
    if args.group_split_col and args.group_split_col in X_train.columns:
        groups = X_train[args.group_split_col].fillna("MISSING").astype(str).values
        splitter = GroupShuffleSplit(n_splits=1, test_size=args.val_fraction, random_state=args.seed)
        train_idx, val_idx = next(splitter.split(np.zeros(n), y, groups=groups))
        print(f"[split] GroupShuffleSplit using {args.group_split_col}")
        return train_idx, val_idx

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.val_fraction, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(np.zeros(n), y))
    print("[split] StratifiedShuffleSplit")
    return train_idx, val_idx


def build_optimizer(model: TweetRoleClassifier, cfg: RunConfig):
    head_lr = cfg.head_lr if cfg.head_lr is not None else cfg.lr

    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    encoder_decay = []
    encoder_no_decay = []
    head_decay = []
    head_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_encoder = name.startswith("encoder.")
        is_no_decay = any(nd in name for nd in no_decay)

        if is_encoder and is_no_decay:
            encoder_no_decay.append(param)
        elif is_encoder:
            encoder_decay.append(param)
        elif is_no_decay:
            head_no_decay.append(param)
        else:
            head_decay.append(param)

    return torch.optim.AdamW(
        [
            {"params": encoder_decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
            {"params": encoder_no_decay, "lr": cfg.lr, "weight_decay": 0.0},
            {"params": head_decay, "lr": head_lr, "weight_decay": cfg.weight_decay},
            {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
        ]
    )


def run_one_experiment(
    cfg: RunConfig,
    X_train: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    challenge_ids_test: np.ndarray,
    X_meta_train: np.ndarray,
    X_meta_test: np.ndarray,
    metadata_preprocessor: MetadataPreprocessor,
    args,
    device: torch.device,
) -> None:
    run_dir = ensure_dir(Path(args.output_dir) / "runs" / cfg.run_id)
    done_path = run_dir / "DONE"
    failed_path = run_dir / "FAILED"

    if args.skip_done and done_path.exists():
        print(f"\n[skip] {cfg.run_id} already done.")
        return

    if args.only_run and cfg.run_id not in args.only_run:
        return

    print("\n" + "=" * 90)
    print(f"[run] {cfg.run_id}")
    print("=" * 90)
    print(cfg)

    set_seed(cfg.seed)

    save_json(run_dir / "config.json", asdict(cfg))

    # Tokenizer and text.
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name,
        local_files_only=args.local_files_only,
        use_fast=True,
    )
    sep_token = tokenizer.sep_token or "[SEP]"

    train_texts = build_model_texts(X_train, cfg.text_variant, sep_token=sep_token)
    test_texts = build_model_texts(X_test, cfg.text_variant, sep_token=sep_token)

    token_cache_dir = ensure_dir(Path(args.output_dir) / "token_cache")
    train_ids, train_mask = tokenize_texts_cached(
        train_texts,
        tokenizer,
        cfg.model_name,
        "train",
        cfg.text_variant,
        cfg.max_length,
        token_cache_dir,
        force_rebuild=args.force_tokenize,
        batch_size=args.tokenize_batch_size,
    )
    test_ids, test_mask = tokenize_texts_cached(
        test_texts,
        tokenizer,
        cfg.model_name,
        "test",
        cfg.text_variant,
        cfg.max_length,
        token_cache_dir,
        force_rebuild=args.force_tokenize,
        batch_size=args.tokenize_batch_size,
    )

    train_idx, val_idx = make_splits(X_train, y, args)

    use_meta = cfg.use_meta
    meta_dim = X_meta_train.shape[1] if use_meta else 0

    train_ds = EncodedTweetDataset(
        train_ids,
        train_mask,
        meta=X_meta_train,
        labels=y,
        indices=train_idx,
        use_meta=use_meta,
    )

    pin_memory = (device.type == "cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )

    val_loader = None
    if val_idx is not None:
        val_ds = EncodedTweetDataset(
            train_ids,
            train_mask,
            meta=X_meta_train,
            labels=y,
            indices=val_idx,
            use_meta=use_meta,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=(args.num_workers > 0),
            drop_last=False,
        )

    test_ds = EncodedTweetDataset(
        test_ids,
        test_mask,
        meta=X_meta_test,
        labels=None,
        indices=None,
        use_meta=use_meta,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )

    model = TweetRoleClassifier(
        cfg.model_name,
        meta_dim=meta_dim,
        pooling=cfg.pooling,
        dropout=cfg.dropout,
        meta_hidden=cfg.meta_hidden,
        hidden_head=cfg.hidden_head,
        local_files_only=args.local_files_only,
        use_safetensors=True,
    ).to(device)

    if args.compile:
        print("[compile] torch.compile enabled")
        model = torch.compile(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, cfg)

    steps_per_epoch = math.ceil(len(train_loader) / max(1, args.grad_accum_steps))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(cfg.warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    amp_enabled = args.amp and device.type == "cuda"
    if args.amp_dtype == "bf16":
        amp_dtype = torch.bfloat16
        scaler = None  # bfloat16 does not need gradient scaling.
    elif args.amp_dtype == "fp16":
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    else:
        raise ValueError("--amp-dtype must be bf16 or fp16")

    best_val_acc = -1.0
    best_epoch = -1
    best_model_path = run_dir / "model.pt"
    train_log_path = run_dir / "train_log.csv"

    run_start = time.time()

    try:
        for epoch in range(1, cfg.epochs + 1):
            epoch_start = time.time()
            print(f"\n[{cfg.run_id}] epoch {epoch}/{cfg.epochs}")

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
                max_grad_norm=args.max_grad_norm,
            )

            val_loss = np.nan
            val_acc = np.nan
            if val_loader is not None:
                val_loss, val_acc = evaluate(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )

            elapsed = time.time() - epoch_start

            row = {
                "timestamp": now_str(),
                "run_id": cfg.run_id,
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "elapsed_sec": elapsed,
                "model_name": cfg.model_name,
                "pooling": cfg.pooling,
                "text_variant": cfg.text_variant,
                "use_meta": cfg.use_meta,
                "max_length": cfg.max_length,
                "lr": cfg.lr,
                "dropout": cfg.dropout,
                "seed": cfg.seed,
            }
            append_row_csv(train_log_path, row)
            append_row_csv(Path(args.output_dir) / "epoch_results.csv", row)

            print(
                f"[{cfg.run_id}] epoch {epoch}: "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss if not np.isnan(val_loss) else 'NA'} "
                f"val_acc={val_acc if not np.isnan(val_acc) else 'NA'} "
                f"elapsed={elapsed:.1f}s"
            )

            # Save best if validation exists, otherwise save final at the end.
            if val_loader is not None:
                if val_acc > best_val_acc:
                    best_val_acc = float(val_acc)
                    best_epoch = epoch
                    if args.save_models:
                        torch.save(
                            {
                                "model_state_dict": model.state_dict(),
                                "config": asdict(cfg),
                                "metadata_columns": metadata_preprocessor.output_columns,
                                "metadata_preprocess_path": str(Path(args.output_dir) / "metadata_preprocess.json"),
                                "train_mode": args.train_mode,
                                "best_epoch": best_epoch,
                                "best_val_acc": best_val_acc,
                            },
                            best_model_path,
                        )
                        print(f"[save] best model -> {best_model_path}")

        # In full mode, save final model.
        if val_loader is None:
            best_epoch = cfg.epochs
            best_val_acc = np.nan
            if args.save_models:
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(cfg),
                        "metadata_columns": metadata_preprocessor.output_columns,
                        "metadata_preprocess_path": str(Path(args.output_dir) / "metadata_preprocess.json"),
                        "train_mode": args.train_mode,
                        "best_epoch": best_epoch,
                        "best_val_acc": best_val_acc,
                    },
                    best_model_path,
                )
                print(f"[save] final model -> {best_model_path}")

        # If split mode and save_models is true, reload best before predicting.
        if val_loader is not None and args.save_models and best_model_path.exists():
            checkpoint = torch.load(best_model_path, map_location=device)
            if hasattr(model, "_orig_mod"):  # torch.compile wrapper
                model._orig_mod.load_state_dict(checkpoint["model_state_dict"])
            else:
                model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[load] best checkpoint epoch={best_epoch} val_acc={best_val_acc}")

        # Predict test.
        prob1 = predict_proba(
            model=model,
            loader=test_loader,
            device=device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        pred = (prob1 >= args.prediction_threshold).astype(int)

        prob_df = pd.DataFrame({
            "ID": challenge_ids_test,
            "prob_1": prob1,
            "prob_0": 1.0 - prob1,
            "Prediction": pred,
        })
        prob_path = run_dir / "probabilities.csv"
        prob_df.to_csv(prob_path, index=False)

        sub_path = run_dir / "submission.csv"
        prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)

        total_elapsed = time.time() - run_start

        final_row = {
            "timestamp": now_str(),
            "run_id": cfg.run_id,
            "status": "OK",
            "submission_file": str(sub_path),
            "probabilities_file": str(prob_path),
            "model_file": str(best_model_path) if args.save_models else "",
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "total_elapsed_sec": total_elapsed,
            "model_name": cfg.model_name,
            "pooling": cfg.pooling,
            "text_variant": cfg.text_variant,
            "use_meta": cfg.use_meta,
            "max_length": cfg.max_length,
            "lr": cfg.lr,
            "dropout": cfg.dropout,
            "epochs": cfg.epochs,
            "seed": cfg.seed,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "train_mode": args.train_mode,
            "manual_kaggle_score": "",
        }
        append_row_csv(Path(args.output_dir) / "global_results.csv", final_row)

        # Optional: also call user's utility if available.
        if args.call_utils_log:
            try:
                from utilsProjet import log_experiment
                log_experiment(
                    submission_filename=str(sub_path),
                    model_description=json.dumps(asdict(cfg), ensure_ascii=False),
                    cv_accuracy=float(best_val_acc) if not np.isnan(best_val_acc) else np.nan,
                    results_csv=str(Path(args.output_dir) / "utilsProjet_model_results.csv"),
                    model=model,
                    save_model=False,  # model is already saved above
                    model_type="pytorch",
                    model_filename=str(best_model_path.name),
                    extra_save_data={
                        "config": asdict(cfg),
                        "probabilities_file": str(prob_path),
                    },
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
                "model_name": cfg.model_name,
                "pooling": cfg.pooling,
                "text_variant": cfg.text_variant,
                "use_meta": cfg.use_meta,
                "max_length": cfg.max_length,
                "lr": cfg.lr,
                "dropout": cfg.dropout,
                "epochs": cfg.epochs,
                "seed": cfg.seed,
                "train_mode": args.train_mode,
            },
        )
        print(f"[FAILED] {cfg.run_id}")
        print(err)
        if not args.continue_on_error:
            raise

    finally:
        # Clean GPU memory between runs.
        try:
            del model
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs_cluster")

    parser.add_argument("--x-train", type=str, default=None)
    parser.add_argument("--y-train", type=str, default=None)
    parser.add_argument("--x-test", type=str, default=None)

    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--tokenize-batch-size", type=int, default=4096)

    parser.add_argument("--train-mode", type=str, default="full", choices=["full", "split"])
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--group-split-col", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)

    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force-tokenize", action="store_true")
    parser.add_argument("--force-metadata", action="store_true")
    parser.add_argument("--skip-done", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prediction-threshold", type=float, default=0.5)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--call-utils-log", action=argparse.BooleanOptionalAction, default=False)

    # Restrict to selected run IDs.
    parser.add_argument("--only-run", nargs="*", default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    output_dir = ensure_dir(args.output_dir)
    ensure_dir(output_dir / "runs")
    ensure_dir(output_dir / "token_cache")

    # A100 performance settings.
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
    X_train = pd.read_csv(x_train_path, low_memory=False)
    print(f"[load] {y_train_path}")
    y_df = pd.read_csv(y_train_path, low_memory=False)
    print(f"[load] {x_test_path}")
    X_test = pd.read_csv(x_test_path, low_memory=False)

    # Labels.
    if "label" in y_df.columns:
        y = y_df["label"].values.astype(int)
    else:
        # fallback: first numeric-looking column
        y = y_df.iloc[:, 0].values.astype(int)

    if len(y) != len(X_train):
        raise ValueError(f"len(y)={len(y)} but len(X_train)={len(X_train)}")

    # Kaggle IDs.
    if "challenge_id" in X_test.columns:
        challenge_ids_test = X_test["challenge_id"].values
    elif "ID" in X_test.columns:
        challenge_ids_test = X_test["ID"].values
    else:
        raise ValueError("Could not find challenge_id or ID in X_kaggle.csv")

    print(f"[data] X_train={X_train.shape}, y={y.shape}, X_test={X_test.shape}")
    print(f"[labels] mean={y.mean():.4f}, counts={dict(pd.Series(y).value_counts().sort_index())}")

    X_meta_train, X_meta_test, metadata_preprocessor = load_or_build_metadata(
        X_train,
        X_test,
        output_dir=output_dir,
        force_rebuild=args.force_metadata,
    )
    print(f"[metadata] dim={X_meta_train.shape[1]}")

    runs = get_default_runs()
    print(f"[runs] {len(runs)} runs configured")
    if args.only_run:
        print(f"[runs] only running: {args.only_run}")

    save_json(output_dir / "all_run_configs.json", {"runs": [asdict(r) for r in runs]})

    global_start = time.time()
    for i, cfg in enumerate(runs, start=1):
        print(f"\n########## RUN {i}/{len(runs)}: {cfg.run_id} ##########")
        run_one_experiment(
            cfg=cfg,
            X_train=X_train,
            y=y,
            X_test=X_test,
            challenge_ids_test=challenge_ids_test,
            X_meta_train=X_meta_train,
            X_meta_test=X_meta_test,
            metadata_preprocessor=metadata_preprocessor,
            args=args,
            device=device,
        )

    print("\nAll requested runs finished.")
    print(f"Total elapsed: {(time.time() - global_start) / 3600:.2f} h")
    print(f"Global results: {output_dir / 'global_results.csv'}")


if __name__ == "__main__":
    main()
