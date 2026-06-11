#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_user_transformer_campaign_v1.py

Transformers "ancienne famille deep" réentraînés dans le cadre Laurent/user-level.

Objectif :
  - reprendre CamemBERT-base et Twitter-XLM-R ;
  - utiliser GroupKFold par user_key ;
  - ajouter les agrégats utilisateur comme metadata ;
  - pondérer les tweets par 1/u_ntweets ;
  - lisser les probas par user_key ;
  - calibrer le seuil sur OOF lissé ;
  - sortir probabilities.csv + submission.csv + oof_predictions.csv.

Entrées attendues :
  data/X_train.csv
  data/y_train.csv
  data/X_kaggle.csv

Lancement recommandé :
  python run_user_transformer_campaign_v1.py \
    --data-dir data \
    --out-dir user_transformer_campaign_v1 \
    --folds 5 \
    --only-run CAM_USER_Y11BAL_l256 TXLMR_USER_Y26_l256

Pour debug rapide :
  python run_user_transformer_campaign_v1.py \
    --data-dir data \
    --out-dir debug_user_transformer \
    --folds 3 \
    --limit 5000 \
    --epochs 1 \
    --only-run CAM_USER_Y11BAL_l256

Notes :
  - Par défaut, les modèles foldés ne sont PAS conservés pour éviter des dossiers énormes.
  - Utiliser --save-models si on veut garder les checkpoints.
  - Le modèle test final est une moyenne des prédictions des modèles foldés.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
import os
import random
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


# ============================================================
# Config
# ============================================================

@dataclass
class RunConfig:
    run_id: str
    model_name: str
    text_mode: str = "v2_no_source"

    max_length: int = 256
    pooling: str = "cls_mean"  # cls, mean, cls_mean
    meta_hidden: int = 256
    head_hidden: int = 512
    dropout: float = 0.25

    epochs: int = 4
    freeze_epochs: int = 1
    batch_size: int = 16
    grad_accum_steps: int = 1
    lr_encoder: float = 5e-6
    lr_head: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.08

    use_user_agg: bool = True
    use_user_weight: bool = True
    use_class_weight: bool = True
    source_top_n: int = 20
    domain_top_n: int = 20

    use_safetensors: bool = False


def default_runs() -> List[RunConfig]:
    return [
        RunConfig(
            run_id="CAM_USER_Y11BAL_l256",
            model_name="camembert-base",
            text_mode="v2_no_source",
            max_length=256,
            pooling="cls_mean",
            meta_hidden=256,
            head_hidden=512,
            dropout=0.30,
            epochs=4,
            freeze_epochs=1,
            batch_size=16,
            grad_accum_steps=1,
            lr_encoder=5e-6,
            lr_head=5e-4,
            weight_decay=0.01,
            warmup_ratio=0.08,
            use_safetensors=False,
        ),
        RunConfig(
            run_id="TXLMR_USER_Y26_l256",
            model_name="cardiffnlp/twitter-xlm-roberta-base",
            text_mode="v2_no_source",
            max_length=256,
            pooling="cls_mean",
            meta_hidden=256,
            head_hidden=512,
            dropout=0.30,
            epochs=4,
            freeze_epochs=1,
            batch_size=12,
            grad_accum_steps=1,
            lr_encoder=5e-6,
            lr_head=5e-4,
            weight_decay=0.01,
            warmup_ratio=0.08,
            use_safetensors=False,
        ),
        # Variante un peu plus "Y11 simple" pour contrôler si la big head est trop forte.
        RunConfig(
            run_id="TXLMR_USER_Y11BAL_l256",
            model_name="cardiffnlp/twitter-xlm-roberta-base",
            text_mode="v2_no_source",
            max_length=256,
            pooling="cls_mean",
            meta_hidden=128,
            head_hidden=256,
            dropout=0.25,
            epochs=4,
            freeze_epochs=1,
            batch_size=12,
            grad_accum_steps=1,
            lr_encoder=8e-6,
            lr_head=3e-4,
            weight_decay=0.01,
            warmup_ratio=0.08,
            use_safetensors=False,
        ),
        # Variante CamemBERT sans quoted/bio agressif : utile si v2_no_source surfit encore.
        RunConfig(
            run_id="CAM_USER_TWEETONLY_l256",
            model_name="camembert-base",
            text_mode="tweet_only",
            max_length=256,
            pooling="cls_mean",
            meta_hidden=256,
            head_hidden=512,
            dropout=0.30,
            epochs=4,
            freeze_epochs=1,
            batch_size=16,
            grad_accum_steps=1,
            lr_encoder=5e-6,
            lr_head=5e-4,
            weight_decay=0.01,
            warmup_ratio=0.08,
            use_safetensors=False,
        ),
    ]


EMPTY_STRINGS = {"", "nan", "none", "null", "[]", "{}", "na", "n/a", "<na>", "missing"}


# ============================================================
# General utils
# ============================================================

def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(p: Path | str) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: Path | str, obj) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def append_csv(path: Path | str, row: dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_label_column(y_df: pd.DataFrame) -> str:
    for c in ["label", "Label", "target", "Target", "y", "Y", "class", "Class", "Prediction", "prediction"]:
        if c in y_df.columns:
            return c
    non_id = [c for c in y_df.columns if c.lower() not in {"id", "challenge_id"}]
    if len(non_id) == 1:
        return non_id[0]
    return y_df.columns[-1]


def load_csv_data(data_dir: str | Path, limit: Optional[int] = None):
    data_dir = Path(data_dir)
    X_train = pd.read_csv(data_dir / "X_train.csv", low_memory=False).reset_index(drop=True)
    y_df = pd.read_csv(data_dir / "y_train.csv", low_memory=False)
    X_test = pd.read_csv(data_dir / "X_kaggle.csv", low_memory=False).reset_index(drop=True)

    label_col = find_label_column(y_df)

    if "challenge_id" in X_train.columns and "challenge_id" in y_df.columns:
        tmp = X_train[["challenge_id"]].merge(y_df[["challenge_id", label_col]], on="challenge_id", how="left")
        if tmp[label_col].isna().any():
            raise ValueError("Certains challenge_id de X_train ne matchent pas y_train.")
        y = tmp[label_col].astype(int).to_numpy()
    else:
        y = y_df[label_col].astype(int).to_numpy()

    if "challenge_id" in X_test.columns:
        test_ids = X_test["challenge_id"].to_numpy()
    elif "ID" in X_test.columns:
        test_ids = X_test["ID"].to_numpy()
    else:
        raise ValueError("X_kaggle.csv doit contenir challenge_id ou ID.")

    if limit is not None:
        X_train = X_train.iloc[:limit].reset_index(drop=True)
        y = y[:limit]
        # pour debug, garder tout le test n'est pas nécessaire
        X_test = X_test.iloc[: min(limit, len(X_test))].reset_index(drop=True)
        test_ids = test_ids[: len(X_test)]

    print(f"[data] train={X_train.shape}, test={X_test.shape}, y_mean={y.mean():.5f}")
    return X_train, y, X_test, test_ids


# ============================================================
# Text / columns
# ============================================================

def get_col(df: pd.DataFrame, candidates: Iterable[str], default: str = "") -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return df[c]
    return pd.Series([default] * len(df), index=df.index)


def clean_str_series(s: pd.Series) -> pd.Series:
    out = s.astype("object").where(s.notna(), "").astype(str).map(html.unescape)
    out = out.mask(out.str.lower().isin(EMPTY_STRINGS), "")
    return out.fillna("")


def normalize_text(s: pd.Series, lower: bool = True, strip_punct: bool = False) -> pd.Series:
    out = clean_str_series(s)
    if lower:
        out = out.str.lower()
    out = out.str.replace(r"https?://\S+|www\.\S+", " URL ", regex=True)
    out = out.str.replace(r"@\w+", " @USER ", regex=True)
    if strip_punct:
        out = out.str.replace(r"[^0-9a-zA-ZÀ-ÿ#@_]+", " ", regex=True)
    out = out.str.replace(r"\s+", " ", regex=True).str.strip()
    out = out.mask(out.str.lower().isin(EMPTY_STRINGS), "")
    return out.fillna("")


def first_nonempty(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    out = pd.Series([""] * len(df), index=df.index, dtype="object")
    for c in cols:
        if c in df.columns:
            s = clean_str_series(df[c])
            mask = out.str.len().eq(0) & s.str.len().gt(0)
            out.loc[mask] = s.loc[mask]
    return out.fillna("").astype(str)


def build_texts(df: pd.DataFrame, text_mode: str) -> pd.Series:
    main = first_nonempty(df, [
        "extended_tweet.full_text",
        "full_text",
        "expanded_text",
        "text",
        "tweet",
        "content",
    ])
    bio = clean_str_series(get_col(df, ["user.description", "description", "bio"]))
    quoted = first_nonempty(df, [
        "quoted_status.extended_tweet.full_text",
        "quoted_status.full_text",
        "quoted_status.text",
        "quoted_text",
    ])

    if text_mode == "tweet_only":
        txt = main
    elif text_mode == "tweet_bio":
        txt = (main + " </s> " + bio).str.strip()
    elif text_mode == "v2_no_source":
        # Volontairement pas de source brute.
        txt = (main + " </s> " + bio + " </s> " + quoted).str.strip()
    else:
        raise ValueError(f"text_mode inconnu: {text_mode}")

    txt = txt.fillna("").astype(str)
    txt = txt.mask(txt.str.len().eq(0), " ")
    return txt


def parse_source_value(x) -> str:
    if pd.isna(x):
        return ""
    x = html.unescape(str(x))
    m = re.search(r">([^<]+)<", x)
    if m:
        x = m.group(1)
    else:
        x = re.sub(r"<.*?>", " ", x)
    x = re.sub(r"\s+", " ", x).strip().lower()
    return "" if x in EMPTY_STRINGS else x


def parse_source_series(s: pd.Series) -> pd.Series:
    return s.map(parse_source_value).astype(str)


def extract_domain_value(x) -> str:
    if pd.isna(x):
        return ""
    x = html.unescape(str(x)).strip()
    if x.lower() in EMPTY_STRINGS:
        return ""
    m = re.search(r'href=["\']([^"\']+)["\']', x)
    if m:
        x = m.group(1)
    if not re.match(r"^[a-z]+://", x, flags=re.I):
        x = "http://" + x
    try:
        u = urlparse(x)
        netloc = u.netloc.lower()
        netloc = netloc.split("@")[-1].split(":")[0]
        netloc = re.sub(r"^www\.", "", netloc)
        return "" if netloc in EMPTY_STRINGS else netloc
    except Exception:
        return ""


def extract_domain_series(s: pd.Series) -> pd.Series:
    return s.map(extract_domain_value).astype(str)


def parse_date_series(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s, format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
    fb = pd.to_datetime(s, errors="coerce", utc=True)
    return dt.fillna(fb)


def to_num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").fillna(0).astype("float64")


def bool_to_float(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype="float64")
    return (
        df[col].astype(str).str.lower().str.strip()
        .map({"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "yes": 1.0, "no": 0.0})
        .fillna(0.0)
        .astype("float64")
    )


def user_key_from_df(df: pd.DataFrame) -> pd.Series:
    # Même idée que Laurent : date de création compte + couleurs de profil.
    candidates = [
        "user.created_at",
        "user.profile_link_color",
        "user.profile_sidebar_fill_color",
        "user.profile_text_color",
        "user.profile_background_color",
    ]
    missing = [c for c in candidates if c not in df.columns]
    if missing:
        print(f"[warning] colonnes user_key manquantes: {missing}")

    parts = []
    for c in candidates:
        if c in df.columns:
            parts.append(clean_str_series(df[c]).astype(str))
        else:
            parts.append(pd.Series([""] * len(df), index=df.index))

    raw = parts[0]
    for p in parts[1:]:
        raw = raw + "||" + p

    def h(x):
        return hashlib.md5(x.encode("utf-8", errors="ignore")).hexdigest()

    key = raw.map(h)
    return key


# ============================================================
# Metadata + user aggregates
# ============================================================

AUTO_SOURCE_PAT = re.compile(
    r"buffer|hootsuite|tweetdeck|dlvr|ifttt|zapier|sprout|socialflow|twitterfeed|crowdfire|metricool|later|agorapulse|publer|echobox",
    flags=re.I,
)

SHORTENER_DOMAINS = {
    "bit.ly", "ow.ly", "buff.ly", "dlvr.it", "cutt.ly", "tinyurl.com",
    "t.co", "goo.gl", "is.gd", "trib.al", "ift.tt", "lnkd.in",
}


def add_text_stats(feat: Dict[str, pd.Series], prefix: str, s: pd.Series):
    txt = clean_str_series(s)
    length = txt.str.len().replace(0, np.nan)
    feat[f"{prefix}__len"] = txt.str.len()
    feat[f"{prefix}__words"] = txt.str.split().str.len().fillna(0)
    feat[f"{prefix}__mentions"] = txt.str.count(r"@\w+")
    feat[f"{prefix}__hashtags"] = txt.str.count(r"#\w+")
    feat[f"{prefix}__urls"] = txt.str.count(r"https?://|www\.")
    feat[f"{prefix}__excl"] = txt.str.count(r"!")
    feat[f"{prefix}__quest"] = txt.str.count(r"\?")
    feat[f"{prefix}__digits"] = txt.str.count(r"\d")
    feat[f"{prefix}__upper_ratio"] = (txt.str.count(r"[A-ZÀ-Ý]") / length).fillna(0)


def make_top_onehots(values_train: pd.Series, values_test: pd.Series, prefix: str, top_n: int) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    all_values = pd.concat([values_train, values_test], axis=0).fillna("").astype(str).replace("", "__MISSING__")
    top = all_values.value_counts().head(top_n).index.tolist()

    def build(v):
        v = v.fillna("").astype(str).replace("", "__MISSING__")
        out = {}
        for cat in top:
            safe = re.sub(r"[^a-zA-Z0-9]+", "_", cat)[:40]
            out[f"{prefix}__{safe}"] = (v == cat).astype(float)
        out[f"{prefix}__OTHER"] = (~v.isin(top)).astype(float)
        return pd.DataFrame(out, index=v.index)

    tr = build(values_train)
    te = build(values_test)
    return tr, te, list(tr.columns)


def build_base_meta(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: RunConfig):
    all_train_feat: Dict[str, pd.Series] = {}
    all_test_feat: Dict[str, pd.Series] = {}

    def add_pair(name: str, tr, te):
        all_train_feat[name] = pd.to_numeric(pd.Series(tr, index=train_df.index), errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
        all_test_feat[name] = pd.to_numeric(pd.Series(te, index=test_df.index), errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)

    numeric_cols = [
        "user.listed_count",
        "user.favourites_count",
        "user.statuses_count",
        "user.followers_count",
        "user.friends_count",
        "retweet_count",
        "favorite_count",
        "quote_count",
        "reply_count",
    ]
    for c in numeric_cols:
        tr = to_num(train_df, c).clip(lower=0)
        te = to_num(test_df, c).clip(lower=0)
        add_pair(f"raw__{c}", tr, te)
        add_pair(f"log1p__{c}", np.log1p(tr), np.log1p(te))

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
        "user.verified",
        "user.profile_background_tile",
        "user.profile_use_background_image",
    ]
    for c in bool_cols:
        add_pair(f"bool__{c}", bool_to_float(train_df, c), bool_to_float(test_df, c))

    # Presence flags.
    presence_cols = [
        "user.description",
        "user.location",
        "user.url",
        "user.profile_banner_url",
        "entities.urls",
        "entities.hashtags",
        "entities.user_mentions",
        "entities.media",
        "extended_entities.media",
        "in_reply_to_status_id",
        "in_reply_to_user_id",
        "in_reply_to_screen_name",
        "quoted_status_id",
        "quoted_status.text",
        "quoted_status.extended_tweet.full_text",
        "quoted_status.user.id",
        "quoted_status.user.screen_name",
    ]
    for c in presence_cols:
        tr = clean_str_series(get_col(train_df, [c])).str.len().gt(0).astype(float)
        te = clean_str_series(get_col(test_df, [c])).str.len().gt(0).astype(float)
        add_pair(f"has__{c}", tr, te)

    # Dates/account age.
    tweet_tr = parse_date_series(get_col(train_df, ["created_at"]))
    tweet_te = parse_date_series(get_col(test_df, ["created_at"]))
    user_tr = parse_date_series(get_col(train_df, ["user.created_at"]))
    user_te = parse_date_series(get_col(test_df, ["user.created_at"]))

    add_pair("tweet_hour", tweet_tr.dt.hour.fillna(-1), tweet_te.dt.hour.fillna(-1))
    add_pair("tweet_dow", tweet_tr.dt.dayofweek.fillna(-1), tweet_te.dt.dayofweek.fillna(-1))
    add_pair("tweet_month", tweet_tr.dt.month.fillna(-1), tweet_te.dt.month.fillna(-1))
    add_pair("user_created_year", user_tr.dt.year.fillna(-1), user_te.dt.year.fillna(-1))

    age_tr = ((tweet_tr - user_tr).dt.total_seconds() / 86400.0).where(lambda x: x >= 0).fillna(0)
    age_te = ((tweet_te - user_te).dt.total_seconds() / 86400.0).where(lambda x: x >= 0).fillna(0)
    add_pair("account_age_days", age_tr, age_te)
    add_pair("log1p_account_age_days", np.log1p(age_tr), np.log1p(age_te))

    statuses_tr = to_num(train_df, "user.statuses_count").clip(lower=0)
    statuses_te = to_num(test_df, "user.statuses_count").clip(lower=0)
    listed_tr = to_num(train_df, "user.listed_count").clip(lower=0)
    listed_te = to_num(test_df, "user.listed_count").clip(lower=0)
    fav_tr = to_num(train_df, "user.favourites_count").clip(lower=0)
    fav_te = to_num(test_df, "user.favourites_count").clip(lower=0)

    add_pair("listed_per_1k_statuses", 1000.0 * listed_tr / statuses_tr.replace(0, np.nan), 1000.0 * listed_te / statuses_te.replace(0, np.nan))
    add_pair("favourites_per_status", fav_tr / statuses_tr.replace(0, np.nan), fav_te / statuses_te.replace(0, np.nan))
    add_pair("statuses_per_day", statuses_tr / age_tr.replace(0, np.nan), statuses_te / age_te.replace(0, np.nan))

    # Text stats.
    train_main = first_nonempty(train_df, ["extended_tweet.full_text", "full_text", "expanded_text", "text"])
    test_main = first_nonempty(test_df, ["extended_tweet.full_text", "full_text", "expanded_text", "text"])
    train_bio = get_col(train_df, ["user.description", "description", "bio"])
    test_bio = get_col(test_df, ["user.description", "description", "bio"])
    tr_tmp: Dict[str, pd.Series] = {}
    te_tmp: Dict[str, pd.Series] = {}
    add_text_stats(tr_tmp, "main_text", train_main)
    add_text_stats(te_tmp, "main_text", test_main)
    add_text_stats(tr_tmp, "bio", train_bio)
    add_text_stats(te_tmp, "bio", test_bio)
    for k in tr_tmp:
        add_pair(k, tr_tmp[k], te_tmp[k])

    # Source/client/domain.
    source_tr = parse_source_series(get_col(train_df, ["source"]))
    source_te = parse_source_series(get_col(test_df, ["source"]))
    domain_tr = extract_domain_series(get_col(train_df, ["user.url", "url"]))
    domain_te = extract_domain_series(get_col(test_df, ["user.url", "url"]))

    auto_tr = source_tr.str.contains(AUTO_SOURCE_PAT, regex=True).astype(float)
    auto_te = source_te.str.contains(AUTO_SOURCE_PAT, regex=True).astype(float)
    add_pair("src_is_automation", auto_tr, auto_te)

    short_tr = domain_tr.isin(SHORTENER_DOMAINS).astype(float)
    short_te = domain_te.isin(SHORTENER_DOMAINS).astype(float)
    add_pair("user_url_is_shortener", short_tr, short_te)

    src_tr_oh, src_te_oh, _ = make_top_onehots(source_tr, source_te, "source_top", cfg.source_top_n)
    dom_tr_oh, dom_te_oh, _ = make_top_onehots(domain_tr, domain_te, "domain_top", cfg.domain_top_n)

    meta_train = pd.DataFrame(all_train_feat, index=train_df.index)
    meta_test = pd.DataFrame(all_test_feat, index=test_df.index)

    meta_train = pd.concat([meta_train, src_tr_oh, dom_tr_oh], axis=1)
    meta_test = pd.concat([meta_test, src_te_oh, dom_te_oh], axis=1)

    aux = {
        "source_train": source_tr,
        "source_test": source_te,
        "domain_train": domain_tr,
        "domain_test": domain_te,
    }

    return meta_train.replace([np.inf, -np.inf], np.nan).fillna(0), meta_test.replace([np.inf, -np.inf], np.nan).fillna(0), aux


def add_user_aggregates(meta: pd.DataFrame, user_key: pd.Series, source: pd.Series) -> pd.DataFrame:
    out = meta.copy()
    user_key = user_key.reset_index(drop=True).astype(str)
    source = source.reset_index(drop=True).astype(str)

    g = out.groupby(user_key, sort=False)

    # Colonnes fortes, si présentes.
    candidates = [
        "log1p__user.listed_count",
        "log1p__user.statuses_count",
        "log1p__user.favourites_count",
        "log1p__user.followers_count",
        "log1p__user.friends_count",
        "listed_per_1k_statuses",
        "favourites_per_status",
        "statuses_per_day",
        "account_age_days",
        "bool__is_quote_status",
        "has__in_reply_to_user_id",
        "has__quoted_status_id",
        "main_text__len",
        "main_text__mentions",
        "main_text__hashtags",
        "main_text__urls",
        "src_is_automation",
        "user_url_is_shortener",
        "has__user.url",
        "has__user.description",
    ]
    cols = [c for c in candidates if c in out.columns]

    for c in cols:
        out[f"u_mean__{c}"] = g[c].transform("mean")
        out[f"u_std__{c}"] = g[c].transform("std").fillna(0)
        out[f"u_min__{c}"] = g[c].transform("min")
        out[f"u_max__{c}"] = g[c].transform("max")

    # Compteurs utilisateurs.
    out["u_ntweets"] = g[cols[0]].transform("size") if cols else user_key.groupby(user_key).transform("size").astype(float)

    src_df = pd.DataFrame({"user_key": user_key, "source": source})
    nsrc = src_df.groupby("user_key")["source"].transform(lambda x: x.replace("", np.nan).nunique()).fillna(0).astype(float)
    out["u_nsrc"] = nsrc.to_numpy()

    if "src_is_automation" in out.columns:
        out["u_frac_auto"] = g["src_is_automation"].transform("mean")
        out["u_any_auto"] = g["src_is_automation"].transform("max")
    if "user_url_is_shortener" in out.columns:
        out["u_any_shortener"] = g["user_url_is_shortener"].transform("max")
    if "has__in_reply_to_user_id" in out.columns:
        out["u_frac_reply"] = g["has__in_reply_to_user_id"].transform("mean")
    if "has__quoted_status_id" in out.columns:
        out["u_frac_quote"] = g["has__quoted_status_id"].transform("mean")
    if "main_text__urls" in out.columns:
        out["u_frac_url"] = g["main_text__urls"].transform(lambda x: (x > 0).mean())

    return out.replace([np.inf, -np.inf], np.nan).fillna(0)


def build_metadata(train_df: pd.DataFrame, test_df: pd.DataFrame, train_user_key: pd.Series, test_user_key: pd.Series, cfg: RunConfig):
    meta_tr, meta_te, aux = build_base_meta(train_df, test_df, cfg)

    if cfg.use_user_agg:
        meta_tr = add_user_aggregates(meta_tr, train_user_key, aux["source_train"])
        meta_te = add_user_aggregates(meta_te, test_user_key, aux["source_test"])

    # Align.
    all_cols = list(dict.fromkeys(list(meta_tr.columns) + list(meta_te.columns)))
    meta_tr = meta_tr.reindex(columns=all_cols, fill_value=0)
    meta_te = meta_te.reindex(columns=all_cols, fill_value=0)

    return meta_tr.astype("float32"), meta_te.astype("float32"), aux


# ============================================================
# Group CV / smoothing
# ============================================================

def make_group_folds(y: np.ndarray, groups: pd.Series, n_splits: int, seed: int):
    groups = groups.astype(str).to_numpy()
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(sgkf.split(np.zeros(len(y)), y, groups))
    except Exception as e:
        print(f"[warning] StratifiedGroupKFold indisponible/échoué ({e}); fallback GroupKFold.")
        gkf = GroupKFold(n_splits=n_splits)
        return list(gkf.split(np.zeros(len(y)), y, groups))


def smooth_by_user(proba: np.ndarray, user_key: pd.Series) -> np.ndarray:
    s = pd.Series(proba)
    return s.groupby(user_key.reset_index(drop=True).astype(str)).transform("mean").to_numpy()


def best_threshold(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    # Grille fine autour de la zone utile + quantiles pour gérer les distributions bizarres.
    grid = np.unique(np.concatenate([
        np.linspace(0.30, 0.70, 161),
        np.quantile(p, np.linspace(0.01, 0.99, 200)),
    ]))
    best_t = 0.5
    best_acc = accuracy_score(y, (p > 0.5).astype(int))
    for t in grid:
        acc = accuracy_score(y, (p > t).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return best_t, float(best_acc)


# ============================================================
# Tokenization / Dataset
# ============================================================

def tokenize_texts(tokenizer, texts: pd.Series, max_length: int, batch_size: int = 4096):
    input_ids = []
    attention_masks = []
    texts_list = texts.fillna(" ").astype(str).tolist()
    for i in range(0, len(texts_list), batch_size):
        batch = texts_list[i:i + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_attention_mask=True,
        )
        input_ids.append(np.asarray(enc["input_ids"], dtype=np.int32))
        attention_masks.append(np.asarray(enc["attention_mask"], dtype=np.int8))
    return np.vstack(input_ids), np.vstack(attention_masks)


class TweetDataset(Dataset):
    def __init__(self, input_ids, attention_mask, meta, y=None, sample_weight=None):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.meta = np.asarray(meta, dtype=np.float32)
        self.y = None if y is None else np.asarray(y, dtype=np.float32)
        self.sample_weight = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float32)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "meta": torch.tensor(self.meta[idx], dtype=torch.float32),
        }
        if self.y is not None:
            item["y"] = torch.tensor(self.y[idx], dtype=torch.float32)
        if self.sample_weight is not None:
            item["sample_weight"] = torch.tensor(self.sample_weight[idx], dtype=torch.float32)
        return item


# ============================================================
# Model
# ============================================================

class TransformerWithMeta(nn.Module):
    def __init__(self, model_name: str, n_meta: int, cfg: RunConfig, local_files_only: bool = False):
        super().__init__()
        self.cfg = cfg
        self.encoder = AutoModel.from_pretrained(
            model_name,
            local_files_only=local_files_only,
            use_safetensors=cfg.use_safetensors,
        )
        hidden = self.encoder.config.hidden_size
        self.pooling = cfg.pooling

        self.meta_net = nn.Sequential(
            nn.Linear(n_meta, cfg.meta_hidden),
            nn.LayerNorm(cfg.meta_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        if cfg.pooling == "cls_mean":
            text_dim = hidden * 2
        else:
            text_dim = hidden

        self.head = nn.Sequential(
            nn.Linear(text_dim + cfg.meta_hidden, cfg.head_hidden),
            nn.LayerNorm(cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.head_hidden, 1),
        )

    def set_encoder_trainable(self, trainable: bool):
        for p in self.encoder.parameters():
            p.requires_grad = trainable

    def pool(self, outputs, attention_mask):
        last = outputs.last_hidden_state
        cls = last[:, 0, :]
        mask = attention_mask.unsqueeze(-1).float()
        mean = (last * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        if self.pooling == "cls":
            return cls
        if self.pooling == "mean":
            return mean
        if self.pooling == "cls_mean":
            return torch.cat([cls, mean], dim=1)
        raise ValueError(f"pooling inconnu: {self.pooling}")

    def forward(self, input_ids, attention_mask, meta):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_repr = self.pool(out, attention_mask)
        meta_repr = self.meta_net(meta)
        x = torch.cat([text_repr, meta_repr], dim=1)
        return self.head(x).squeeze(-1)


# ============================================================
# Train/eval
# ============================================================

@torch.no_grad()
def predict_model(model, loader, device) -> np.ndarray:
    model.eval()
    preds = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        meta = batch["meta"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask, meta=meta)
        p = torch.sigmoid(logits).detach().cpu().numpy()
        preds.append(p)
    return np.concatenate(preds)


def train_one_fold(
    cfg: RunConfig,
    fold: int,
    model_name: str,
    tokenizer,
    train_ids,
    train_mask,
    train_meta,
    y,
    sample_weight,
    tr_idx,
    va_idx,
    test_ids_tok,
    test_mask,
    test_meta,
    run_dir: Path,
    device,
    seed: int,
    local_files_only: bool,
    num_workers: int,
    save_models: bool,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    set_seed(seed + fold * 100)

    scaler = StandardScaler()
    meta_tr = scaler.fit_transform(train_meta[tr_idx])
    meta_va = scaler.transform(train_meta[va_idx])
    meta_test = scaler.transform(test_meta)

    train_ds = TweetDataset(train_ids[tr_idx], train_mask[tr_idx], meta_tr, y[tr_idx], sample_weight[tr_idx])
    val_ds = TweetDataset(train_ids[va_idx], train_mask[va_idx], meta_va, y[va_idx], sample_weight[va_idx])
    test_ds = TweetDataset(test_ids_tok, test_mask, meta_test, None, None)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size * 2, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    model = TransformerWithMeta(model_name, n_meta=train_meta.shape[1], cfg=cfg, local_files_only=local_files_only)
    model.to(device)

    # class weight
    if cfg.use_class_weight:
        w = sample_weight[tr_idx]
        pos_w = w[y[tr_idx] == 0].sum() / max(w[y[tr_idx] == 1].sum(), 1e-8)
        pos_weight = torch.tensor(float(pos_w), dtype=torch.float32, device=device)
    else:
        pos_weight = None

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": cfg.lr_encoder},
            {"params": head_params, "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )

    total_steps = math.ceil(len(train_loader) / cfg.grad_accum_steps) * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler_amp = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_acc = -1.0
    best_epoch = -1
    best_ckpt = run_dir / f"tmp_best_fold{fold}.pt"

    for epoch in range(1, cfg.epochs + 1):
        trainable = epoch > cfg.freeze_epochs
        model.set_encoder_trainable(trainable)
        model.train()

        optimizer.zero_grad(set_to_none=True)
        losses = []

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            meta = batch["meta"].to(device)
            labels = batch["y"].to(device)
            weights = batch["sample_weight"].to(device)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(input_ids=input_ids, attention_mask=attention_mask, meta=meta)
                loss_vec = criterion(logits, labels)
                loss = (loss_vec * weights).sum() / weights.sum().clamp(min=1.0)
                loss = loss / cfg.grad_accum_steps

            scaler_amp.scale(loss).backward()

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler_amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_amp.step(optimizer)
                scaler_amp.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            losses.append(float(loss.detach().cpu()) * cfg.grad_accum_steps)

        val_p = predict_model(model, val_loader, device)
        val_acc = accuracy_score(y[va_idx], (val_p > 0.5).astype(int))
        val_ll = log_loss(y[va_idx], np.clip(val_p, 1e-6, 1 - 1e-6))

        print(
            f"[fold {fold}] epoch={epoch}/{cfg.epochs} "
            f"encoder_trainable={trainable} loss={np.mean(losses):.5f} "
            f"val_acc={val_acc:.5f} val_logloss={val_ll:.5f}"
        )

        if val_acc > best_acc:
            best_acc = float(val_acc)
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "scaler_mean": scaler.mean_,
                    "scaler_scale": scaler.scale_,
                    "cfg": asdict(cfg),
                    "fold": fold,
                    "best_acc": best_acc,
                    "best_epoch": best_epoch,
                },
                best_ckpt,
            )

    # Recharger best.
    # PyTorch >= 2.6 uses weights_only=True by default.
    # Here the checkpoint is created by this same script a few lines above,
    # and contains small numpy arrays in addition to tensors, so we explicitly
    # allow the full trusted checkpoint load.
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    val_p = predict_model(model, val_loader, device)
    test_p = predict_model(model, test_loader, device)

    if save_models:
        keep_path = run_dir / f"model_fold{fold}.pt"
        shutil.move(str(best_ckpt), str(keep_path))
    else:
        try:
            best_ckpt.unlink()
        except FileNotFoundError:
            pass

    info = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_val_acc_raw_05": float(accuracy_score(y[va_idx], (val_p > 0.5).astype(int))),
        "best_val_logloss": float(log_loss(y[va_idx], np.clip(val_p, 1e-6, 1 - 1e-6))),
    }
    return val_p, test_p, info


def run_one(
    cfg: RunConfig,
    X_train: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    test_ids: np.ndarray,
    args,
    device,
):
    out_dir = Path(args.out_dir)
    run_dir = ensure_dir(out_dir / "runs" / cfg.run_id)
    done_path = run_dir / "DONE"
    failed_path = run_dir / "FAILED"

    if done_path.exists() and not args.force:
        print(f"[skip] {cfg.run_id} déjà DONE")
        return

    print("\n" + "=" * 120)
    print(f"[run] {cfg.run_id}")
    print("=" * 120)
    print(cfg)
    save_json(run_dir / "config.json", asdict(cfg))

    try:
        start = time.time()

        train_user_key = user_key_from_df(X_train)
        test_user_key = user_key_from_df(X_test)

        print(f"[user_key] train groups={train_user_key.nunique()} mean_rows={len(train_user_key)/train_user_key.nunique():.3f}")
        print(f"[user_key] test groups={test_user_key.nunique()} mean_rows={len(test_user_key)/test_user_key.nunique():.3f}")

        texts_train = build_texts(X_train, cfg.text_mode)
        texts_test = build_texts(X_test, cfg.text_mode)

        meta_train_df, meta_test_df, aux = build_metadata(X_train, X_test, train_user_key, test_user_key, cfg)
        meta_cols = list(meta_train_df.columns)
        print(f"[meta] n_features={len(meta_cols)}")

        # user weights
        if cfg.use_user_weight:
            counts = train_user_key.groupby(train_user_key).transform("size").astype(float).to_numpy()
            sample_weight = 1.0 / counts
            sample_weight = sample_weight / np.mean(sample_weight)
        else:
            sample_weight = np.ones(len(y), dtype=np.float32)

        local_files_only = bool(args.offline)
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, local_files_only=local_files_only, use_fast=True)

        print("[tokenize] train")
        train_ids, train_mask = tokenize_texts(tokenizer, texts_train, cfg.max_length)
        print("[tokenize] test")
        test_ids_tok, test_mask = tokenize_texts(tokenizer, texts_test, cfg.max_length)

        train_meta = meta_train_df.to_numpy(dtype=np.float32)
        test_meta = meta_test_df.to_numpy(dtype=np.float32)

        folds = make_group_folds(y, train_user_key, args.folds, args.seed)
        oof = np.zeros(len(y), dtype=float)
        test_fold_preds = []
        fold_infos = []

        for fold, (tr_idx, va_idx) in enumerate(folds, start=1):
            print("\n" + "-" * 100)
            print(f"[{cfg.run_id}] fold {fold}/{len(folds)} train={len(tr_idx)} val={len(va_idx)}")
            print("-" * 100)

            val_p, test_p, info = train_one_fold(
                cfg=cfg,
                fold=fold,
                model_name=cfg.model_name,
                tokenizer=tokenizer,
                train_ids=train_ids,
                train_mask=train_mask,
                train_meta=train_meta,
                y=y,
                sample_weight=sample_weight,
                tr_idx=tr_idx,
                va_idx=va_idx,
                test_ids_tok=test_ids_tok,
                test_mask=test_mask,
                test_meta=test_meta,
                run_dir=run_dir,
                device=device,
                seed=args.seed,
                local_files_only=local_files_only,
                num_workers=args.num_workers,
                save_models=args.save_models,
            )
            oof[va_idx] = val_p
            test_fold_preds.append(test_p)
            fold_infos.append(info)
            append_csv(out_dir / "fold_results.csv", {"timestamp": now_str(), "run_id": cfg.run_id, **info})

        test_raw = np.mean(np.vstack(test_fold_preds), axis=0)

        oof_smooth = smooth_by_user(oof, train_user_key)
        test_smooth = smooth_by_user(test_raw, test_user_key)

        th_raw, acc_raw_cal = best_threshold(y, oof)
        th_smooth, acc_smooth_cal = best_threshold(y, oof_smooth)

        acc_raw_05 = accuracy_score(y, (oof > 0.5).astype(int))
        acc_smooth_05 = accuracy_score(y, (oof_smooth > 0.5).astype(int))
        ll_raw = log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6))
        ll_smooth = log_loss(y, np.clip(oof_smooth, 1e-6, 1 - 1e-6))

        print("\n[oof]")
        print(f"raw@0.5      = {acc_raw_05:.6f}")
        print(f"smooth@0.5   = {acc_smooth_05:.6f}")
        print(f"raw_cal      = {acc_raw_cal:.6f} threshold={th_raw:.5f}")
        print(f"smooth_cal   = {acc_smooth_cal:.6f} threshold={th_smooth:.5f}")
        print(f"logloss raw  = {ll_raw:.6f}")
        print(f"logloss smth = {ll_smooth:.6f}")

        # Outputs
        oof_df = pd.DataFrame({
            "index": np.arange(len(y)),
            "user_key": train_user_key,
            "y_true": y,
            "proba_raw": oof,
            "proba_smooth": oof_smooth,
            "Prediction_05_raw": (oof > 0.5).astype(int),
            "Prediction_05_smooth": (oof_smooth > 0.5).astype(int),
            "Prediction_cal_smooth": (oof_smooth > th_smooth).astype(int),
        })
        oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)

        prob_df = pd.DataFrame({
            "ID": test_ids,
            "user_key": test_user_key,
            "proba_raw": test_raw,
            "proba_final_deploy": test_smooth,
            "threshold": th_smooth,
            "Prediction_05": (test_smooth > 0.5).astype(int),
            "Prediction": (test_smooth > th_smooth).astype(int),
        })
        prob_df.to_csv(run_dir / "probabilities.csv", index=False)
        prob_df[["ID", "Prediction"]].to_csv(run_dir / "submission.csv", index=False)
        prob_df[["ID", "Prediction_05"]].rename(columns={"Prediction_05": "Prediction"}).to_csv(run_dir / "submission_05.csv", index=False)

        result = {
            "timestamp": now_str(),
            "run_id": cfg.run_id,
            "status": "OK",
            "model_name": cfg.model_name,
            "text_mode": cfg.text_mode,
            "n_train": int(len(y)),
            "n_test": int(len(test_ids)),
            "n_user_train": int(train_user_key.nunique()),
            "n_user_test": int(test_user_key.nunique()),
            "n_meta_features": int(len(meta_cols)),
            "oof_acc_raw_05": float(acc_raw_05),
            "oof_acc_smooth_05": float(acc_smooth_05),
            "oof_acc_raw_cal": float(acc_raw_cal),
            "threshold_raw": float(th_raw),
            "oof_acc_smooth_cal": float(acc_smooth_cal),
            "threshold": float(th_smooth),
            "oof_logloss_raw": float(ll_raw),
            "oof_logloss_smooth": float(ll_smooth),
            "test_positive_rate": float(prob_df["Prediction"].mean()),
            "elapsed_sec": float(time.time() - start),
            "folds": fold_infos,
            **asdict(cfg),
        }
        save_json(run_dir / "result.json", result)
        append_csv(out_dir / "global_results.csv", result)
        save_json(run_dir / "feature_info.json", {"meta_columns": meta_cols})

        done_path.write_text(f"done {now_str()}\n", encoding="utf-8")
        if failed_path.exists():
            failed_path.unlink()

        print(f"[done] {cfg.run_id}: {run_dir}")

    except Exception:
        import traceback
        tb = traceback.format_exc()
        failed_path.write_text(tb, encoding="utf-8")
        append_csv(out_dir / "global_results.csv", {
            "timestamp": now_str(),
            "run_id": cfg.run_id,
            "status": "FAILED",
            "error": tb.splitlines()[-1] if tb.splitlines() else "unknown",
        })
        print(tb)
        if not args.continue_on_error:
            raise


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, default="user_transformer_campaign_v1")
    p.add_argument("--only-run", nargs="*", default=None)
    p.add_argument("--list-runs", action="store_true")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None, help="Override epochs for all runs.")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size for all runs.")
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--offline", action="store_true", help="Use local_files_only=True.")
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    args = parse_args()
    runs = default_runs()

    if args.list_runs:
        for r in runs:
            print(r.run_id)
        return

    if args.only_run:
        req = set(args.only_run)
        missing = req - {r.run_id for r in runs}
        if missing:
            print(f"[warning] runs inconnus: {sorted(missing)}")
        runs = [r for r in runs if r.run_id in req]

    if args.epochs is not None:
        for r in runs:
            r.epochs = args.epochs
    if args.batch_size is not None:
        for r in runs:
            r.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        for r in runs:
            r.grad_accum_steps = args.grad_accum_steps

    out_dir = ensure_dir(args.out_dir)
    save_json(out_dir / "all_run_configs.json", [asdict(r) for r in runs])

    set_seed(args.seed)
    device = get_device()
    print(f"[device] {device}")

    X_train, y, X_test, test_ids = load_csv_data(args.data_dir, limit=args.limit)

    print(f"[runs] {len(runs)}")
    for i, cfg in enumerate(runs, start=1):
        print(f"\n########## RUN {i}/{len(runs)}: {cfg.run_id} ##########")
        run_one(cfg, X_train, y, X_test, test_ids, args, device)

    print("\nAll requested user-transformer runs finished.")
    print(f"Results: {Path(args.out_dir) / 'global_results.csv'}")


if __name__ == "__main__":
    main()
