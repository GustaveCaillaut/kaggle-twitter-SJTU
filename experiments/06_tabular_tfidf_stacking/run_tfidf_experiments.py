#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_tfidf_experiments.py

TF-IDF experiments for the Twitter role Kaggle task.

Goal:
- create a third family of models, different from Transformer and CatBoost;
- produce OOF predictions and test probabilities so that the models can be fused/stacked later.

Expected data:
    data/X_train.csv
    data/y_train.csv
    data/X_kaggle.csv

Launch:
    python run_tfidf_experiments.py \
      --data-dir data \
      --output-dir outputs_tfidf \
      --continue-on-error

Useful:
    python run_tfidf_experiments.py --list-runs

    python run_tfidf_experiments.py \
      --data-dir data \
      --output-dir outputs_tfidf \
      --only-run TF_FULL_BIO_LOC_SRC_DOMAIN_LOGREG_C4
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler


EMPTY_STRINGS = {"", "nan", "none", "null", "[]", "{}", "na", "n/a", "<na>"}


# ============================================================
# Config
# ============================================================

@dataclass
class TfidfRunConfig:
    run_id: str
    text_mode: str = "full_text"  # full_text, full_bio, full_rich, full_rich_quote
    model_type: str = "logreg"    # logreg, sgd_logloss
    seed: int = 42
    n_splits: int = 5

    # TF-IDF params.
    word_ngram_min: int = 1
    word_ngram_max: int = 2
    char_ngram_min: int = 3
    char_ngram_max: int = 5
    word_max_features: int = 200_000
    char_max_features: int = 300_000
    min_df: int = 2
    max_df: float = 0.98
    sublinear_tf: bool = True

    # Optional numeric metadata appended to sparse TF-IDF.
    include_numeric: bool = False

    # Model params.
    C: float = 4.0
    class_weight: Optional[str] = "balanced"
    max_iter: int = 3000
    params: Dict[str, Any] = field(default_factory=dict)


# ============================================================
# General utilities
# ============================================================

def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def append_row_csv(path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def find_label_column(y_df: pd.DataFrame) -> str:
    candidates = ["label", "Label", "target", "Target", "y", "Y", "class", "Class", "prediction", "Prediction"]
    for c in candidates:
        if c in y_df.columns:
            return c
    non_id_cols = [c for c in y_df.columns if c.lower() not in {"challenge_id", "id"}]
    if len(non_id_cols) == 1:
        return non_id_cols[0]
    return y_df.columns[-1]


def load_kaggle_data(data_dir: str | Path = "data"):
    data_dir = Path(data_dir)
    x_train_path = data_dir / "X_train.csv"
    y_train_path = data_dir / "y_train.csv"
    x_test_path = data_dir / "X_kaggle.csv"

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

    print(f"[data] X_train={X_train.shape}, X_test={X_test.shape}, y_mean={y.mean():.4f}")
    return X_train, y, X_test, test_ids


# ============================================================
# Text / metadata preparation
# ============================================================

def get_series(df: pd.DataFrame, col: str, default: str = "") -> pd.Series:
    if col in df.columns:
        return df[col]
    return pd.Series([default] * len(df), index=df.index)


def clean_text_series(s: pd.Series) -> pd.Series:
    out = (
        s.astype("object")
        .where(s.notna(), "")
        .astype(str)
        .map(html.unescape)
        .str.replace(r"https?://\S+|www\.\S+", " URL ", regex=True)
        .str.replace(r"@\w+", " @USER ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    out = out.mask(out.str.lower().isin(EMPTY_STRINGS), "")
    return out.fillna("")


def clean_cat_text_series(s: pd.Series) -> pd.Series:
    """
    Category-ish strings to inject into TF-IDF text.
    Keep words but normalize aggressively.
    """
    out = (
        s.astype("object")
        .where(s.notna(), "")
        .astype(str)
        .map(html.unescape)
        .str.lower()
        .str.strip()
        .str.replace(r"https?://\S+|www\.\S+", " URL ", regex=True)
        .str.replace(r"@\w+", " USERNAME ", regex=True)
        .str.replace(r"[^0-9a-zA-ZÀ-ÿ_#@./:-]+", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    out = out.mask(out.isin(EMPTY_STRINGS), "")
    return out.fillna("")


def coalesce_text(df: pd.DataFrame, cols: List[str]) -> pd.Series:
    out = pd.Series([""] * len(df), index=df.index, dtype="object")
    for c in cols:
        if c in df.columns:
            s = df[c].fillna("").astype(str)
            mask = out.str.len().eq(0) & s.str.len().gt(0) & ~s.str.lower().isin(["nan", "none"])
            out.loc[mask] = s.loc[mask]
    return out.fillna("").astype(str)


def parse_source_client_value(x: Any) -> str:
    if pd.isna(x):
        return ""
    x = html.unescape(str(x))
    m = re.search(r">([^<]+)<", x)
    if m:
        val = m.group(1).strip().lower()
    else:
        val = re.sub(r"<.*?>", " ", x)
        val = re.sub(r"\s+", " ", val).strip().lower()
    if val in EMPTY_STRINGS:
        return ""
    return val


def parse_source_client_series(s: pd.Series) -> pd.Series:
    return s.map(parse_source_client_value).astype(str)


def extract_domain_value(x: Any) -> str:
    if pd.isna(x):
        return ""
    x = html.unescape(str(x)).strip()
    if x.lower() in EMPTY_STRINGS:
        return ""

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
        return "" if netloc in EMPTY_STRINGS else netloc
    except Exception:
        return ""


def extract_domain_series(s: pd.Series) -> pd.Series:
    return s.map(extract_domain_value).astype(str)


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
    return clean_cat_text_series(s).ne("")


def has_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.zeros(len(df)), index=df.index, dtype="float64")
    return nonempty_mask(df[col]).astype(float)


def build_best_main_text(df: pd.DataFrame) -> pd.Series:
    """
    Recreate and slightly harden the old full_text construction:
    extended_tweet.full_text > full_text > text.
    """
    return coalesce_text(df, ["extended_tweet.full_text", "full_text", "text"])


def join_parts(parts: List[Tuple[str, pd.Series]]) -> pd.Series:
    out = pd.Series([""] * len(parts[0][1]), index=parts[0][1].index, dtype="object")
    for tag, s in parts:
        ss = s.fillna("").astype(str)
        # Add tag only if content exists.
        add = np.where(ss.str.len().to_numpy() > 0, f" {tag} " + ss, "")
        out = out + pd.Series(add, index=ss.index)
    return out.str.replace(r"\s+", " ", regex=True).str.strip()


def build_text_features(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    main = clean_text_series(build_best_main_text(df))
    bio = clean_text_series(get_series(df, "user.description"))
    loc = clean_cat_text_series(get_series(df, "user.location"))
    src = clean_cat_text_series(parse_source_client_series(get_series(df, "source")))
    domain = clean_cat_text_series(extract_domain_series(get_series(df, "user.url")))

    reply_screen = clean_cat_text_series(get_series(df, "in_reply_to_screen_name"))
    lang = clean_cat_text_series(get_series(df, "lang"))
    user_lang = clean_cat_text_series(get_series(df, "user.lang"))

    quoted = clean_text_series(coalesce_text(
        df,
        ["quoted_status.extended_tweet.full_text", "quoted_status.full_text", "quoted_status.text"],
    ))

    # The single text column is intentional: it lets word and char TF-IDF mix fields.
    if mode == "full_text":
        text = main

    elif mode == "full_bio":
        text = join_parts([
            ("[TWEET]", main),
            ("[BIO]", bio),
        ])

    elif mode == "full_rich":
        text = join_parts([
            ("[TWEET]", main),
            ("[BIO]", bio),
            ("[LOC]", loc),
            ("[SRC]", src),
            ("[DOMAIN]", domain),
            ("[LANG]", lang),
            ("[ULANG]", user_lang),
        ])

    elif mode == "full_rich_reply":
        text = join_parts([
            ("[TWEET]", main),
            ("[BIO]", bio),
            ("[LOC]", loc),
            ("[SRC]", src),
            ("[DOMAIN]", domain),
            ("[REPLYTO]", reply_screen),
            ("[LANG]", lang),
            ("[ULANG]", user_lang),
        ])

    elif mode == "full_rich_quote":
        text = join_parts([
            ("[TWEET]", main),
            ("[BIO]", bio),
            ("[LOC]", loc),
            ("[SRC]", src),
            ("[DOMAIN]", domain),
            ("[QUOTE]", quoted),
            ("[LANG]", lang),
            ("[ULANG]", user_lang),
        ])

    else:
        raise ValueError(f"Unknown text_mode: {mode}")

    return pd.DataFrame({"text": text})


def build_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lightweight numeric V3-ish metadata.
    Categorical fields are injected into text, not one-hot encoded here.
    """
    feat: Dict[str, pd.Series] = {}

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
        feat[f"log1p__{col}"] = np.log1p(x)
        feat[f"raw__{col}"] = x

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
        feat[f"bool__{col}"] = bool_to_float(df, col)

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
        "place",
        "geo",
        "coordinates",
    ]
    for col in presence_cols:
        feat[f"has__{col}"] = has_col(df, col)

    # Default profile image flag.
    profile_img = clean_cat_text_series(get_series(df, "user.profile_image_url"))
    feat["profile_image_is_default"] = profile_img.str.contains("default_profile_images|default_profile", regex=True, na=False).astype(float)

    out = pd.DataFrame(feat, index=df.index)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_features_for_run(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    cfg: TfidfRunConfig,
    output_dir: Path,
    force_rebuild: bool = False,
):
    cache_dir = ensure_dir(output_dir / "feature_cache")
    cache_path = cache_dir / f"tfidf_features_{cfg.text_mode}_num{int(cfg.include_numeric)}.joblib"

    if cache_path.exists() and not force_rebuild:
        obj = joblib.load(cache_path)
        return obj["X_train"], obj["X_test"], obj["feature_info"]

    text_tr = build_text_features(X_train_raw, cfg.text_mode)
    text_te = build_text_features(X_test_raw, cfg.text_mode)

    if cfg.include_numeric:
        num_tr = build_numeric_features(X_train_raw)
        num_te = build_numeric_features(X_test_raw)

        all_num_cols = sorted(set(num_tr.columns) | set(num_te.columns))
        num_tr = num_tr.reindex(columns=all_num_cols, fill_value=0.0)
        num_te = num_te.reindex(columns=all_num_cols, fill_value=0.0)

        Xtr = pd.concat([text_tr, num_tr], axis=1)
        Xte = pd.concat([text_te, num_te], axis=1)
        num_cols = all_num_cols
    else:
        Xtr = text_tr
        Xte = text_te
        num_cols = []

    feature_info = {
        "text_mode": cfg.text_mode,
        "include_numeric": cfg.include_numeric,
        "num_cols": num_cols,
        "n_num_cols": len(num_cols),
    }

    joblib.dump({"X_train": Xtr, "X_test": Xte, "feature_info": feature_info}, cache_path)
    print(f"[features] text_mode={cfg.text_mode} include_numeric={cfg.include_numeric} cache={cache_path}")
    return Xtr, Xte, feature_info


# ============================================================
# Pipeline
# ============================================================

def make_preprocessor(cfg: TfidfRunConfig, num_cols: List[str]):
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(cfg.word_ngram_min, cfg.word_ngram_max),
        max_features=cfg.word_max_features,
        min_df=cfg.min_df,
        max_df=cfg.max_df,
        sublinear_tf=cfg.sublinear_tf,
        strip_accents="unicode",
        lowercase=True,
        token_pattern=r"(?u)\b\w[\w#@./:-]+\b",
    )

    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(cfg.char_ngram_min, cfg.char_ngram_max),
        max_features=cfg.char_max_features,
        min_df=cfg.min_df,
        max_df=cfg.max_df,
        sublinear_tf=cfg.sublinear_tf,
        lowercase=True,
    )

    transformers = [
        ("word", word, "text"),
        ("char", char, "text"),
    ]

    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            # with_mean=False is safe with sparse ColumnTransformer output.
            ("scaler", StandardScaler(with_mean=False)),
        ])
        transformers.append(("num", num_pipe, num_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.3)


def make_classifier(cfg: TfidfRunConfig):
    if cfg.model_type == "logreg":
        return LogisticRegression(
            C=cfg.C,
            class_weight=cfg.class_weight,
            solver=cfg.params.get("solver", "saga"),
            max_iter=cfg.max_iter,
            n_jobs=cfg.params.get("n_jobs", -1),
            random_state=cfg.seed,
            verbose=cfg.params.get("verbose", 0),
        )

    if cfg.model_type == "sgd_logloss":
        return SGDClassifier(
            loss="log_loss",
            alpha=cfg.params.get("alpha", 1e-5),
            penalty=cfg.params.get("penalty", "l2"),
            max_iter=cfg.max_iter,
            class_weight=cfg.class_weight,
            random_state=cfg.seed,
            n_jobs=cfg.params.get("n_jobs", -1),
            tol=cfg.params.get("tol", 1e-4),
        )

    raise ValueError(f"Unknown model_type: {cfg.model_type}")


def make_pipeline(cfg: TfidfRunConfig, num_cols: List[str]) -> Pipeline:
    return Pipeline([
        ("preprocess", make_preprocessor(cfg, num_cols)),
        ("clf", make_classifier(cfg)),
    ])


def predict_proba_1(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    p = model.predict_proba(X)
    return p[:, 1]


def best_threshold_by_accuracy(y_true: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    thresholds = np.unique(np.quantile(p, np.linspace(0.005, 0.995, 300)))
    best_t = 0.5
    best_acc = accuracy_score(y_true, (p >= 0.5).astype(int))
    for t in thresholds:
        acc = accuracy_score(y_true, (p >= t).astype(int))
        if acc > best_acc:
            best_t = float(t)
            best_acc = float(acc)
    return best_t, best_acc


# ============================================================
# Run one experiment
# ============================================================

def run_one(
    cfg: TfidfRunConfig,
    X_train_raw: pd.DataFrame,
    y: np.ndarray,
    X_test_raw: pd.DataFrame,
    test_ids: np.ndarray,
    output_dir: Path,
    force_features: bool = False,
) -> Dict[str, Any]:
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
        X_train, X_test, feature_info = build_features_for_run(
            X_train_raw, X_test_raw, cfg, output_dir=output_dir, force_rebuild=force_features
        )
        save_json(run_dir / "feature_info.json", feature_info)
        num_cols = feature_info["num_cols"]

        skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed)
        oof = np.zeros(len(y), dtype=float)
        fold_rows = []

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y), start=1):
            print(f"\n[fold {fold}/{cfg.n_splits}] {cfg.run_id}")
            model = make_pipeline(cfg, num_cols=num_cols)
            model.fit(X_train.iloc[tr_idx], y[tr_idx])

            p_val = predict_proba_1(model, X_train.iloc[va_idx])
            oof[va_idx] = p_val
            pred = (p_val >= 0.5).astype(int)

            fold_acc = accuracy_score(y[va_idx], pred)
            fold_bal = balanced_accuracy_score(y[va_idx], pred)
            fold_ll = log_loss(y[va_idx], np.clip(p_val, 1e-5, 1 - 1e-5))

            row = {
                "timestamp": now_str(),
                "run_id": cfg.run_id,
                "fold": fold,
                "val_acc": fold_acc,
                "val_bal_acc": fold_bal,
                "val_logloss": fold_ll,
                **asdict(cfg),
            }
            fold_rows.append(row)
            append_row_csv(output_dir / "fold_results.csv", row)

            print(f"[fold {fold}] acc={fold_acc:.5f} bal={fold_bal:.5f} logloss={fold_ll:.5f}")

        pred_05 = (oof >= 0.5).astype(int)
        oof_acc = accuracy_score(y, pred_05)
        oof_bal = balanced_accuracy_score(y, pred_05)
        oof_ll = log_loss(y, np.clip(oof, 1e-5, 1 - 1e-5))
        best_t, best_t_acc = best_threshold_by_accuracy(y, oof)

        print("\n[oof]")
        print(f"acc@0.5={oof_acc:.5f} bal={oof_bal:.5f} logloss={oof_ll:.5f}")
        print(f"best_threshold={best_t:.5f} best_acc={best_t_acc:.5f}")

        oof_df = pd.DataFrame({
            "index": np.arange(len(y)),
            "y_true": y,
            "proba_1": oof,
            "Prediction_05": pred_05,
            "Prediction_best_threshold": (oof >= best_t).astype(int),
        })
        oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)

        # Final fit on all train.
        final_model = make_pipeline(cfg, num_cols=num_cols)
        final_model.fit(X_train, y)
        p_test = predict_proba_1(final_model, X_test)

        prob_df = pd.DataFrame({
            "ID": test_ids,
            "proba_1": p_test,
            "proba_0": 1.0 - p_test,
            "Prediction": (p_test >= 0.5).astype(int),
            "Prediction_oof_threshold": (p_test >= best_t).astype(int),
        })

        prob_path = run_dir / "probabilities.csv"
        sub_path = run_dir / "submission.csv"
        sub_t_path = run_dir / "submission_oof_threshold.csv"

        prob_df.to_csv(prob_path, index=False)
        prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)
        prob_df[["ID", "Prediction_oof_threshold"]].rename(
            columns={"Prediction_oof_threshold": "Prediction"}
        ).to_csv(sub_t_path, index=False)

        joblib.dump(final_model, run_dir / "model.joblib")

        elapsed = time.time() - start
        row = {
            "timestamp": now_str(),
            "run_id": cfg.run_id,
            "status": "OK",
            "text_mode": cfg.text_mode,
            "model_type": cfg.model_type,
            "include_numeric": cfg.include_numeric,
            "oof_acc": oof_acc,
            "oof_bal_acc": oof_bal,
            "oof_logloss": oof_ll,
            "oof_best_threshold": best_t,
            "oof_best_threshold_acc": best_t_acc,
            "elapsed_sec": elapsed,
            "submission_file": str(sub_path),
            "submission_oof_threshold_file": str(sub_t_path),
            "probabilities_file": str(prob_path),
            **asdict(cfg),
        }
        append_row_csv(output_dir / "global_results.csv", row)
        save_json(run_dir / "result.json", row)

        done_path.write_text(f"done at {now_str()}\n", encoding="utf-8")
        if failed_path.exists():
            failed_path.unlink()

        print(f"[done] {cfg.run_id}")
        print(f"[submission] {sub_path}")
        return row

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


# ============================================================
# Experiment definitions
# ============================================================

def get_runs() -> List[TfidfRunConfig]:
    return [
        # Old-style baseline: full_text only.
        TfidfRunConfig(
            run_id="TF_FULL_TEXT_LOGREG_C4",
            text_mode="full_text",
            model_type="logreg",
            C=4.0,
            word_max_features=200_000,
            char_max_features=300_000,
            seed=42,
        ),

        # Add user bio.
        TfidfRunConfig(
            run_id="TF_FULL_BIO_LOGREG_C4",
            text_mode="full_bio",
            model_type="logreg",
            C=4.0,
            word_max_features=250_000,
            char_max_features=350_000,
            seed=42,
        ),

        # Add bio/location/source/domain/lang.
        TfidfRunConfig(
            run_id="TF_FULL_RICH_LOGREG_C4",
            text_mode="full_rich",
            model_type="logreg",
            C=4.0,
            word_max_features=300_000,
            char_max_features=400_000,
            seed=42,
        ),

        # Same but slightly stronger regularization.
        TfidfRunConfig(
            run_id="TF_FULL_RICH_LOGREG_C2",
            text_mode="full_rich",
            model_type="logreg",
            C=2.0,
            word_max_features=300_000,
            char_max_features=400_000,
            seed=42,
        ),

        # Add reply target as text token.
        TfidfRunConfig(
            run_id="TF_FULL_RICH_REPLY_LOGREG_C3",
            text_mode="full_rich_reply",
            model_type="logreg",
            C=3.0,
            word_max_features=300_000,
            char_max_features=400_000,
            seed=42,
        ),

        # Add quoted text too. Riskier.
        TfidfRunConfig(
            run_id="TF_FULL_RICH_QUOTE_LOGREG_C3",
            text_mode="full_rich_quote",
            model_type="logreg",
            C=3.0,
            word_max_features=300_000,
            char_max_features=400_000,
            seed=42,
        ),

        # Rich text + lightweight numeric metadata.
        TfidfRunConfig(
            run_id="TF_FULL_RICH_NUM_LOGREG_C3",
            text_mode="full_rich",
            model_type="logreg",
            include_numeric=True,
            C=3.0,
            word_max_features=300_000,
            char_max_features=400_000,
            seed=42,
        ),

        # Faster / different linear model, often useful for ensemble diversity.
        TfidfRunConfig(
            run_id="TF_FULL_RICH_SGD_LOGLOSS",
            text_mode="full_rich",
            model_type="sgd_logloss",
            include_numeric=False,
            max_iter=50,
            class_weight="balanced",
            params={
                "alpha": 1e-5,
                "penalty": "l2",
                "tol": 1e-4,
            },
            word_max_features=300_000,
            char_max_features=400_000,
            seed=42,
        ),
    ]


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--output-dir", type=str, default="outputs_tfidf")
    p.add_argument("--only-run", nargs="*", default=None)
    p.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force-features", action="store_true")
    p.add_argument("--list-runs", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    runs = get_runs()

    if args.list_runs:
        print("Available runs:")
        for r in runs:
            print(" ", r.run_id)
        return

    if args.only_run:
        requested = set(args.only_run)
        missing = requested - {r.run_id for r in runs}
        if missing:
            print(f"[warning] requested runs not found: {sorted(missing)}")
        runs = [r for r in runs if r.run_id in requested]

    output_dir = ensure_dir(args.output_dir)
    ensure_dir(output_dir / "runs")
    save_json(output_dir / "all_run_configs.json", {"runs": [asdict(r) for r in runs]})

    X_train, y, X_test, test_ids = load_kaggle_data(args.data_dir)

    print(f"[runs] {len(runs)} configured")
    for i, cfg in enumerate(runs, start=1):
        print(f"\n########## RUN {i}/{len(runs)}: {cfg.run_id} ##########")
        try:
            run_one(
                cfg,
                X_train_raw=X_train,
                y=y,
                X_test_raw=X_test,
                test_ids=test_ids,
                output_dir=output_dir,
                force_features=args.force_features,
            )
        except Exception:
            if not args.continue_on_error:
                raise

    print("\nAll requested TF-IDF runs finished.")
    print(f"Global results: {output_dir / 'global_results.csv'}")


if __name__ == "__main__":
    main()
