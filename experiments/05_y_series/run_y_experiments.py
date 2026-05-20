#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import math
import re
import html
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import run_base_2 as base


# ============================================================
# Robust HF loading patch
# ============================================================
# Important:
# On force use_safetensors=False pour éviter les crashs intermittents HF
# local_files_only + safetensors_conversion.
# Avec torch>=2.6, charger pytorch_model.bin est OK.
# ============================================================

_OriginalTweetRoleClassifier = base.TweetRoleClassifier


class RobustTweetRoleClassifier(_OriginalTweetRoleClassifier):
    def __init__(self, *args, **kwargs):
        kwargs["use_safetensors"] = False
        super().__init__(*args, **kwargs)


base.TweetRoleClassifier = RobustTweetRoleClassifier


# ============================================================
# Metadata V2
# ============================================================

_ORIGINAL_BUILD_METADATA_FEATURES = base.build_metadata_features


EMPTY_STRINGS = {"", "nan", "none", "null", "[]", "{}", "na", "n/a"}


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_name(x: str, max_len: int = 80) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(x))[:max_len]


def nonempty_mask(s: pd.Series) -> pd.Series:
    ss = s.astype("object")
    st = ss.astype(str).str.strip().str.lower()
    return ss.notna() & ~st.isin(EMPTY_STRINGS)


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


def has_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype="float64")
    return nonempty_mask(df[col]).astype("float64")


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


def parse_date_series(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(
        s,
        format="%a %b %d %H:%M:%S %z %Y",
        errors="coerce",
        utc=True,
    )
    fallback = pd.to_datetime(s, errors="coerce", utc=True)
    return dt.fillna(fallback)


def clean_text(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .str.replace(r"https?://\S+|www\.\S+", " URL ", regex=True)
        .str.replace(r"@\w+", " @USER ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def coalesce_text(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    out = pd.Series([""] * len(df), index=df.index, dtype="object")
    for c in cols:
        if c in df.columns:
            s = df[c].fillna("").astype(str)
            mask = out.str.len().eq(0) & s.str.len().gt(0) & ~s.str.lower().isin(["nan", "none"])
            out.loc[mask] = s.loc[mask]
    return out.fillna("").astype(str)


def add_feature(feat: Dict[str, pd.Series], families: Dict[str, str], name: str, values, family: str):
    s = pd.Series(values)
    s = pd.to_numeric(s, errors="coerce").astype("float64")
    feat[name] = s
    families[name] = family


def add_text_stats(feat, families, prefix: str, s: pd.Series):
    txt = clean_text(s)
    length = txt.str.len().replace(0, np.nan)

    add_feature(feat, families, f"{prefix}__len", txt.str.len(), "text_stats")
    add_feature(feat, families, f"{prefix}__word_count", txt.str.split().str.len().fillna(0), "text_stats")
    add_feature(feat, families, f"{prefix}__url_count", txt.str.count(r"\bURL\b|https?://"), "text_stats")
    add_feature(feat, families, f"{prefix}__mention_count", txt.str.count(r"@USER|@\w+"), "text_stats")
    add_feature(feat, families, f"{prefix}__hashtag_count", txt.str.count(r"#\w+"), "text_stats")
    add_feature(feat, families, f"{prefix}__exclamation_count", txt.str.count(r"!"), "text_stats")
    add_feature(feat, families, f"{prefix}__question_count", txt.str.count(r"\?"), "text_stats")
    add_feature(feat, families, f"{prefix}__uppercase_count", txt.str.count(r"[A-ZÀ-Ý]"), "text_stats")
    add_feature(feat, families, f"{prefix}__uppercase_ratio", txt.str.count(r"[A-ZÀ-Ý]") / length, "text_stats")
    add_feature(feat, families, f"{prefix}__digit_count", txt.str.count(r"\d"), "text_stats")
    add_feature(
        feat,
        families,
        f"{prefix}__emoji_like_count",
        txt.str.count(r"[^\w\s,.!?;:'\"@#/\-()À-ÿ]"),
        "text_stats",
    )


def build_one_v2_frame(
    df: pd.DataFrame,
    *,
    mode: str,
    source_freq: Dict[str, float],
    top_sources: List[str],
    quoted_source_freq: Dict[str, float],
    top_quoted_sources: List[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    feat: Dict[str, pd.Series] = {}
    families: Dict[str, str] = {}

    include_text_stats = mode in {
        "v2_full",
        "v2_no_source",
        "v2_no_ratios",
        "v2_min_quoted",
        "v2_no_quoted",
    }
    include_source = mode not in {"v2_no_source"}
    include_ratios = mode not in {"v2_no_ratios", "source_only"}
    include_min_quoted = mode in {"v2_full", "v2_min_quoted"}
    include_quoted_detail = mode == "v2_full"
    exclude_quoted = mode == "v2_no_quoted"

    if mode == "source_only":
        include_text_stats = False
        include_ratios = False
        include_min_quoted = False
        include_quoted_detail = False
        exclude_quoted = True

    # ---------------------------
    # User core counts
    # ---------------------------
    user_numeric = [
        "user.listed_count",
        "user.favourites_count",
        "user.statuses_count",
    ]
    if mode != "source_only":
        for col in user_numeric:
            x = to_num(df, col).clip(lower=0)
            add_feature(feat, families, f"log1p__{col}", np.log1p(x), "user_core")
            add_feature(feat, families, f"raw__{col}", x, "user_core")

    # ---------------------------
    # Main tweet counts
    # ---------------------------
    tweet_count_cols = [
        "retweet_count",
        "favorite_count",
        "quote_count",
        "reply_count",
    ]
    if mode != "source_only":
        for col in tweet_count_cols:
            x = to_num(df, col).clip(lower=0)
            add_feature(feat, families, f"log1p__{col}", np.log1p(x), "tweet_counts")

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
    ]
    if mode != "source_only":
        for col in bool_cols:
            add_feature(feat, families, f"bool__{col}", bool_to_float(df, col), "bool_flags")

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
    if mode != "source_only":
        for col in presence_cols:
            add_feature(feat, families, f"has__{col}", has_col(df, col), "presence_flags")

    # ---------------------------
    # Time/account age
    # ---------------------------
    if mode != "source_only":
        if "created_at" in df.columns:
            tweet_dt = parse_date_series(df["created_at"])
            add_feature(feat, families, "tweet_hour", tweet_dt.dt.hour.fillna(-1), "time")
            add_feature(feat, families, "tweet_dayofweek", tweet_dt.dt.dayofweek.fillna(-1), "time")
            add_feature(feat, families, "tweet_month", tweet_dt.dt.month.fillna(-1), "time")
        else:
            tweet_dt = None

        if "created_at" in df.columns and "user.created_at" in df.columns:
            user_dt = parse_date_series(df["user.created_at"])
            age_days = (tweet_dt - user_dt).dt.total_seconds() / (3600 * 24)
            age_days = age_days.where(age_days >= 0, np.nan)
            age_safe = age_days.fillna(0)

            add_feature(feat, families, "account_age_days", age_safe, "time_account")
            add_feature(feat, families, "log1p_account_age_days", np.log1p(age_safe), "time_account")
            add_feature(feat, families, "user_created_year", user_dt.dt.year.fillna(-1), "time_account")

            if include_ratios:
                listed = to_num(df, "user.listed_count").clip(lower=0)
                favs = to_num(df, "user.favourites_count").clip(lower=0)
                statuses = to_num(df, "user.statuses_count").clip(lower=0)
                denom_age = age_days.replace(0, np.nan)
                denom_statuses = statuses.replace(0, np.nan)

                add_feature(feat, families, "ratio__listed_per_account_day", listed / denom_age, "user_ratios")
                add_feature(feat, families, "ratio__statuses_per_account_day", statuses / denom_age, "user_ratios")
                add_feature(feat, families, "ratio__favourites_per_account_day", favs / denom_age, "user_ratios")

                add_feature(feat, families, "ratio__listed_per_status", listed / denom_statuses, "user_ratios")
                add_feature(feat, families, "ratio__favourites_per_status", favs / denom_statuses, "user_ratios")

                add_feature(feat, families, "log1p_ratio__listed_per_account_day", np.log1p((listed / denom_age).clip(lower=0)), "user_ratios")
                add_feature(feat, families, "log1p_ratio__statuses_per_account_day", np.log1p((statuses / denom_age).clip(lower=0)), "user_ratios")
                add_feature(feat, families, "log1p_ratio__favourites_per_account_day", np.log1p((favs / denom_age).clip(lower=0)), "user_ratios")
                add_feature(feat, families, "log1p_ratio__listed_per_status", np.log1p((listed / denom_statuses).clip(lower=0)), "user_ratios")
                add_feature(feat, families, "log1p_ratio__favourites_per_status", np.log1p((favs / denom_statuses).clip(lower=0)), "user_ratios")

    # ---------------------------
    # Source features
    # ---------------------------
    if include_source and "source" in df.columns:
        src = df["source"].map(parse_source_client).fillna("MISSING").astype(str)
        add_feature(feat, families, "source_freq_train", src.map(source_freq).fillna(0.0), "source")

        for val in top_sources:
            add_feature(
                feat,
                families,
                f"source_is__{safe_name(val)}",
                (src == val).astype(float),
                "source_onehot",
            )

    # ---------------------------
    # Text-derived stats
    # ---------------------------
    if include_text_stats and mode != "source_only":
        main_text = coalesce_text(df, ["full_text", "expanded_text", "extended_tweet.full_text", "text"])
        bio = df["user.description"] if "user.description" in df.columns else pd.Series([""] * len(df), index=df.index)
        location = df["user.location"] if "user.location" in df.columns else pd.Series([""] * len(df), index=df.index)

        add_text_stats(feat, families, "main_text", main_text)
        add_text_stats(feat, families, "bio", bio)
        add_text_stats(feat, families, "location", location)

    # ---------------------------
    # Minimal quoted information
    # ---------------------------
    if include_min_quoted and not exclude_quoted and mode != "source_only":
        quoted_presence_cols = [
            "quoted_status_id",
            "quoted_status_id_str",
            "quoted_status",
            "quoted_status.text",
            "quoted_status.extended_tweet.full_text",
            "quoted_status_permalink.url",
        ]
        for col in quoted_presence_cols:
            add_feature(feat, families, f"has__{col}", has_col(df, col), "quoted_minimal")

    # ---------------------------
    # Light quoted detail for v2_full only
    # ---------------------------
    if include_quoted_detail and not exclude_quoted and mode != "source_only":
        q_bool_cols = [
            "quoted_status.is_quote_status",
            "quoted_status.truncated",
            "quoted_status.user.verified",
            "quoted_status.user.geo_enabled",
            "quoted_status.user.default_profile",
            "quoted_status.user.default_profile_image",
        ]
        for col in q_bool_cols:
            add_feature(feat, families, f"bool__{col}", bool_to_float(df, col), "quoted_light")

        q_text = coalesce_text(df, ["quoted_status.extended_tweet.full_text", "quoted_status.full_text", "quoted_status.text"])
        add_text_stats(feat, families, "quoted_text", q_text)

        if "quoted_status.source" in df.columns:
            qsrc = df["quoted_status.source"].map(parse_source_client).fillna("MISSING").astype(str)
            add_feature(feat, families, "quoted_source_freq_train", qsrc.map(quoted_source_freq).fillna(0.0), "quoted_light")
            for val in top_quoted_sources:
                add_feature(
                    feat,
                    families,
                    f"quoted_source_is__{safe_name(val)}",
                    (qsrc == val).astype(float),
                    "quoted_light",
                )

    out = pd.DataFrame(feat, index=df.index)
    out = out.replace([np.inf, -np.inf], np.nan)

    return out, families


def build_v2_metadata_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mode: str,
    output_dir: Path,
    force_rebuild: bool = False,
):
    cache_dir = ensure_dir(output_dir / "metadata_cache")
    meta_path = cache_dir / f"metadata_{mode}.joblib"

    if meta_path.exists() and not force_rebuild:
        obj = joblib.load(meta_path)
        return obj["X_meta_train"], obj["X_meta_test"], obj["preprocess_info"]

    # Train-only source vocab/freq.
    if "source" in train_df.columns:
        train_src = train_df["source"].map(parse_source_client).fillna("MISSING").astype(str)
        source_freq = train_src.value_counts(normalize=True).to_dict()
        top_sources = train_src.value_counts().head(40).index.tolist()
    else:
        source_freq = {}
        top_sources = []

    if "quoted_status.source" in train_df.columns:
        train_qsrc = train_df["quoted_status.source"].map(parse_source_client).fillna("MISSING").astype(str)
        quoted_source_freq = train_qsrc.value_counts(normalize=True).to_dict()
        top_quoted_sources = train_qsrc.value_counts().head(20).index.tolist()
    else:
        quoted_source_freq = {}
        top_quoted_sources = []

    train_feat, train_families = build_one_v2_frame(
        train_df,
        mode=mode,
        source_freq=source_freq,
        top_sources=top_sources,
        quoted_source_freq=quoted_source_freq,
        top_quoted_sources=top_quoted_sources,
    )
    test_feat, test_families = build_one_v2_frame(
        test_df,
        mode=mode,
        source_freq=source_freq,
        top_sources=top_sources,
        quoted_source_freq=quoted_source_freq,
        top_quoted_sources=top_quoted_sources,
    )

    # Align train/test.
    all_cols = sorted(set(train_feat.columns) | set(test_feat.columns))
    train_feat = train_feat.reindex(columns=all_cols, fill_value=0)
    test_feat = test_feat.reindex(columns=all_cols, fill_value=0)

    # Remove exact constants on train.
    nunique = train_feat.nunique(dropna=False)
    keep = nunique[nunique > 1].index.tolist()

    train_feat = train_feat[keep].replace([np.inf, -np.inf], np.nan).fillna(0)
    test_feat = test_feat[keep].replace([np.inf, -np.inf], np.nan).fillna(0)

    if len(keep) == 0:
        X_meta_train = np.zeros((len(train_df), 0), dtype=np.float32)
        X_meta_test = np.zeros((len(test_df), 0), dtype=np.float32)
        scaler = None
    else:
        scaler = StandardScaler()
        X_meta_train = scaler.fit_transform(train_feat).astype(np.float32)
        X_meta_test = scaler.transform(test_feat).astype(np.float32)

    families = {}
    families.update(train_families)
    families.update(test_families)

    preprocess_info = {
        "mode": mode,
        "meta_columns": keep,
        "families": {c: families.get(c, "unknown") for c in keep},
        "source_freq": source_freq,
        "top_sources": top_sources,
        "quoted_source_freq": quoted_source_freq,
        "top_quoted_sources": top_quoted_sources,
        "scaler": scaler,
    }

    joblib.dump(
        {
            "X_meta_train": X_meta_train,
            "X_meta_test": X_meta_test,
            "preprocess_info": preprocess_info,
        },
        meta_path,
    )

    print(f"[metadata-v2] mode={mode} dim={X_meta_train.shape[1]} saved to {meta_path}")
    return X_meta_train, X_meta_test, preprocess_info


def build_metadata_features_patched(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    mode: str,
    output_dir: Path,
    force_rebuild: bool = False,
):
    v2_modes = {
        "v2_struct",
        "v2_full",
        "v2_no_source",
        "v2_no_ratios",
        "v2_min_quoted",
        "v2_no_quoted",
        "source_only",
    }

    if mode in v2_modes:
        return build_v2_metadata_features(
            train_df=train_df,
            test_df=test_df,
            mode=mode,
            output_dir=output_dir,
            force_rebuild=force_rebuild,
        )

    return _ORIGINAL_BUILD_METADATA_FEATURES(
        train_df=train_df,
        test_df=test_df,
        mode=mode,
        output_dir=output_dir,
        force_rebuild=force_rebuild,
    )


base.build_metadata_features = build_metadata_features_patched


# ============================================================
# Y experiments
# ============================================================

def get_y_runs():
    txlmr = "cardiffnlp/twitter-xlm-roberta-base"
    camembert = "camembert-base"
    xlmroberta = "xlm-roberta-base"

    return [
        # ------------------------------------------------------------
        # Bloc 1 — ablations fondamentales
        # ------------------------------------------------------------

        # Y1: vrai texte seul Twitter-XLM-R.
        base.RunConfig(
            "Y1_txlmr_text_only_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="none",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y4: texte + metadata V2 structurées non textuelles.
        base.RunConfig(
            "Y4_txlmr_v2_struct_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_struct",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y5: texte + metadata V2 complètes.
        base.RunConfig(
            "Y5_txlmr_v2_full_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_full",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # ------------------------------------------------------------
        # Bloc 2 — comparaison de Transformers
        # ------------------------------------------------------------

        # Y6: CamemBERT texte seul.
        base.RunConfig(
            "Y6_camembert_text_only_l256",
            model_name=camembert,
            pair_variant="empty",
            metadata_mode="none",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y7: CamemBERT + metadata V2.
        base.RunConfig(
            "Y7_camembert_v2_full_l256",
            model_name=camembert,
            pair_variant="empty",
            metadata_mode="v2_full",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y8: XLM-R base texte seul.
        base.RunConfig(
            "Y8_xlmroberta_text_only_l256",
            model_name=xlmroberta,
            pair_variant="empty",
            metadata_mode="none",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y9: XLM-R base + metadata V2.
        base.RunConfig(
            "Y9_xlmroberta_v2_full_l256",
            model_name=xlmroberta,
            pair_variant="empty",
            metadata_mode="v2_full",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # ------------------------------------------------------------
        # Bloc 3 — source / ratios / quoted
        # ------------------------------------------------------------

        # Y10: source uniquement comme metadata.
        base.RunConfig(
            "Y10_txlmr_source_only_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="source_only",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y11: V2 sans source.
        base.RunConfig(
            "Y11_txlmr_v2_no_source_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y12: V2 sans ratios.
        base.RunConfig(
            "Y12_txlmr_v2_no_ratios_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_ratios",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y13: V2 avec quoted minimal.
        base.RunConfig(
            "Y13_txlmr_v2_min_quoted_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_min_quoted",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y14: V2 sans aucune quoted metadata.
        base.RunConfig(
            "Y14_txlmr_v2_no_quoted_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_quoted",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # ------------------------------------------------------------
        # Bloc 4 — Bio légère dans Transformer
        # ------------------------------------------------------------

        # Y15: tweet + bio seulement dans le Transformer, sans quoted/source text.
        base.RunConfig(
            "Y15_txlmr_bio_aux_v2_no_quoted_l256",
            model_name=txlmr,
            pair_variant="bio_only",
            metadata_mode="v2_no_quoted",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # ------------------------------------------------------------
        # Bloc 5 — contexte / epochs plus longs
        # ------------------------------------------------------------

        # Y16: contexte plus long, si la mémoire A100 le permet.
        base.RunConfig(
            "Y16_txlmr_v2_full_l320",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_full",
            pooling="cls",
            max_len=320,
            batch_size=12,
            eval_batch_size=24,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # Y17: X13-like plus long : T1/noaux + old notebook metadata + freeze1 + 6 epochs.
        base.RunConfig(
            "Y17_x13_like_notebook_freeze1_epochs6",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            freeze_encoder_epochs=1,
            epochs=6,
            seed=42,
        ),

        # Y18: Transformer seul plus long.
        base.RunConfig(
            "Y18_txlmr_text_only_l256_epochs6",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="none",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=6,
            seed=42,
        ),

        # Y19: V2 full plus long, au cas où Y5 est prometteur.
        base.RunConfig(
            "Y19_txlmr_v2_full_l256_epochs6",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_full",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=6,
            seed=42,
        ),
    ]




if __name__ == "__main__":
    base.main()
