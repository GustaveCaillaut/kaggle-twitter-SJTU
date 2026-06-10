#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
campaign_user_level_v1.py

Campagne d'expériences user-level construite sur les features Laurent CSV,
avec nos idées ajoutées : CatBoost, LightGBM variants, MLP, text-stack TF-IDF,
early-fusion SVD, P5 network features, source vocab plus large, smoothing user,
calibration OOF groupée.

À placer/lancer à la racine du projet, où existe :
  laurent_user_pipeline_csv_v1/kaggle_src/
  data/X_train.csv, data/y_train.csv, data/X_kaggle.csv

Lancement conseillé :
  python campaign_user_level_v1.py --data-dir data --out-dir campaign_user_level_v1

Sorties :
  campaign_user_level_v1/global_results.csv
  campaign_user_level_v1/runs/<run_id>/probabilities.csv
  campaign_user_level_v1/runs/<run_id>/submission.csv
  campaign_user_level_v1/runs/<run_id>/oof_predictions.csv

Notes :
  - La validation est GroupKFold(user_key).
  - La proba de déploiement est lissée par utilisateur, comme chez Laurent.
  - Le seuil est calibré sur l'OOF lissé.
  - Les modèles absents faute de dépendance (catboost/lightgbm/sklearn) sont skip.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Import du package Laurent CSV
# ---------------------------------------------------------------------------
def import_laurent(root: Path):
    candidates = [
        root / "laurent_user_pipeline_csv_v1",
        root / "tmp_laurent_zip" / "laurent_user_pipeline_csv_v1",
    ]
    for p in candidates:
        if (p / "kaggle_src" / "features.py").exists():
            sys.path.insert(0, str(p))
            from kaggle_src import features as F  # type: ignore
            from kaggle_src import ml  # type: ignore
            from kaggle_src import pipeline as P  # type: ignore
            return F, ml, P, p
    raise FileNotFoundError(
        "Impossible de trouver laurent_user_pipeline_csv_v1/kaggle_src. "
        "Place ce script à la racine du projet."
    )


# ---------------------------------------------------------------------------
# Optional deps
# ---------------------------------------------------------------------------
def has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


HAS_LGBM = has_module("lightgbm")
HAS_CATBOOST = has_module("catboost")
HAS_SKLEARN = has_module("sklearn")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(path: Path, obj: Any):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def append_csv(path: Path, row: Dict[str, Any]):
    ensure_dir(path.parent)
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def accuracy(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    return float((y == pred).mean())


def logloss(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y).astype(float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def best_threshold(y, p, lo=0.35, hi=0.65, n=121):
    grid = np.linspace(lo, hi, n)
    accs = np.array([accuracy(y, p > th) for th in grid])
    i = int(accs.argmax())
    return float(grid[i]), float(accs[i])


def smooth_by_user(proba, user_key):
    s = pd.Series(np.asarray(proba, dtype=float))
    return s.groupby(pd.Series(np.asarray(user_key)).values).transform("mean").values


# ---------------------------------------------------------------------------
# Feature cache
# ---------------------------------------------------------------------------
class FeatureBuilder:
    def __init__(self, root: Path, data_dir: Path, out_dir: Path, seed: int = 42, verbose: bool = True):
        self.root = root
        self.data_dir = data_dir
        self.out_dir = out_dir
        self.seed = seed
        self.verbose = verbose
        self.F, self.ml, self.P, self.laurent_dir = import_laurent(root)
        self._loaded = False
        self._text_oof_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._svd_cache: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray]] = {}

    def load(self):
        if self._loaded:
            return
        F = self.F
        if self.verbose:
            print(f"[features] using Laurent package: {self.laurent_dir}")
            print(f"[features] loading CSV from: {self.data_dir}")
        self.df_train = F.load_features(
            str(self.data_dir / "X_train.csv"),
            label_path=str(self.data_dir / "y_train.csv"),
            verbose=self.verbose,
        )
        self.df_test = F.load_features(
            str(self.data_dir / "X_kaggle.csv"),
            verbose=self.verbose,
        )
        self.y = self.df_train["label"].values.astype(int)
        self.groups = self.df_train["user_key"].values
        self.test_groups = self.df_test["user_key"].values
        self.ids_test = self.df_test["challenge_id"].values
        self.texts_train = self.df_train["text_plus_desc"].fillna("").astype(str).tolist()
        self.texts_test = self.df_test["text_plus_desc"].fillna("").astype(str).tolist()

        # Toujours construire aussi la version user-agg, car c'est le cœur du signal.
        self.df_train_agg = pd.concat([self.df_train, F.add_user_aggregates(self.df_train)], axis=1)
        self.df_test_agg = pd.concat([self.df_test, F.add_user_aggregates(self.df_test)], axis=1)

        # Poids utilisateur 1/u_ntweets.
        ntw = self.df_train.groupby("user_key")["challenge_id"].transform("count").values.astype(float)
        self.sample_weight = 1.0 / np.maximum(ntw, 1.0)

        # Diagnostics.
        diag = {
            "n_train": int(len(self.df_train)),
            "n_test": int(len(self.df_test)),
            "n_users_train": int(pd.Series(self.groups).nunique()),
            "n_users_test": int(pd.Series(self.test_groups).nunique()),
            "train_rows_per_user_mean": float(pd.Series(self.groups).value_counts().mean()),
            "test_rows_per_user_mean": float(pd.Series(self.test_groups).value_counts().mean()),
            "y_mean": float(self.y.mean()),
        }
        save_json(self.out_dir / "feature_diagnostics.json", diag)
        if self.verbose:
            print("[features] diagnostics:", diag)
        self._loaded = True

    def make_meta(self, *, user_agg=True, use_net=False, source_top=12, include_source_cat=False):
        """Retourne X_train_df, X_test_df, meta_info."""
        self.load()
        F = self.F
        P = self.P
        tr = self.df_train_agg if user_agg else self.df_train
        te = self.df_test_agg if user_agg else self.df_test

        base_cols = [c for c in F.feature_columns(tr) if not c.startswith("q_")]
        net_cols = [c for c in F.feature_columns(tr) if c.startswith("q_")]
        meta_cols = base_cols + (net_cols if use_net else [])

        vocab = P._fit_source_vocab(tr, top=source_top)
        src_tr = P._apply_source_vocab(tr, vocab)
        src_te = P._apply_source_vocab(te, vocab)

        Xtr = pd.concat([
            tr[meta_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index(drop=True),
            src_tr.reset_index(drop=True),
        ], axis=1)
        Xte = pd.concat([
            te[meta_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index(drop=True),
            src_te.reset_index(drop=True),
        ], axis=1)

        for c in Xtr.columns:
            Xtr[c] = pd.to_numeric(Xtr[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
            Xte[c] = pd.to_numeric(Xte[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

        cat_cols = []
        if include_source_cat:
            Xtr["source_name_cat"] = tr["source_name"].fillna("unknown").astype(str).values
            Xte["source_name_cat"] = te["source_name"].fillna("unknown").astype(str).values
            cat_cols.append("source_name_cat")

        info = {
            "user_agg": user_agg,
            "use_net": use_net,
            "source_top": source_top,
            "include_source_cat": include_source_cat,
            "n_features": int(Xtr.shape[1]),
            "meta_cols": meta_cols,
            "source_vocab": vocab,
            "cat_cols": cat_cols,
        }
        return Xtr, Xte, info

    def group_folds(self, n_splits=5):
        self.load()
        return list(self.ml.group_kfold_indices(self.groups, n_splits=n_splits, seed=self.seed))

    def text_oof_test(self, kind="tfidf", n_splits=5):
        """OOF + test proba texte. Currently only TF-IDF Laurent TextModel."""
        self.load()
        key = f"{kind}_{n_splits}"
        if key in self._text_oof_cache:
            return self._text_oof_cache[key]
        if kind != "tfidf":
            raise ValueError("Only kind='tfidf' is implemented here.")
        print(f"[text] building OOF/test {kind}")
        oof = np.zeros(len(self.y), dtype=float)
        for fold, (tr_idx, va_idx) in enumerate(self.group_folds(n_splits), start=1):
            print(f"[text fold {fold}/{n_splits}]")
            m = self.ml.TextModel(seed=self.seed).fit([self.texts_train[i] for i in tr_idx], self.y[tr_idx])
            oof[va_idx] = m.predict_proba([self.texts_train[i] for i in va_idx])
        m = self.ml.TextModel(seed=self.seed).fit(self.texts_train, self.y)
        test = m.predict_proba(self.texts_test)
        self._text_oof_cache[key] = (oof, test)
        return oof, test

    def svd_oof_test(self, dim=200, method="svd", n_splits=5):
        self.load()
        key = (dim, method)
        if key in self._svd_cache:
            return self._svd_cache[key]
        print(f"[svd] building OOF/test embeddings dim={dim} method={method}")
        oof = np.zeros((len(self.y), dim), dtype=np.float32)
        for fold, (tr_idx, va_idx) in enumerate(self.group_folds(n_splits), start=1):
            print(f"[svd fold {fold}/{n_splits}]")
            emb = self.ml.TextEmbedder(dim=dim, seed=self.seed, method=method)
            Etr = emb.fit_transform([self.texts_train[i] for i in tr_idx])
            Eva = emb.transform([self.texts_train[i] for i in va_idx])
            oof[va_idx] = Eva.astype(np.float32)
        emb = self.ml.TextEmbedder(dim=dim, seed=self.seed, method=method)
        _ = emb.fit_transform(self.texts_train)
        test = emb.transform(self.texts_test).astype(np.float32)
        self._svd_cache[key] = (oof, test)
        return oof, test


# ---------------------------------------------------------------------------
# Model configs
# ---------------------------------------------------------------------------
@dataclass
class RunConfig:
    run_id: str
    model_type: str  # lgbm, catboost, mlp, logreg
    user_agg: bool = True
    use_net: bool = False
    source_top: int = 12
    include_source_cat: bool = False
    add_text_proba: bool = False
    add_svd_dim: int = 0
    add_svd_method: str = "svd"
    n_splits: int = 5
    seed: int = 42
    params: Dict[str, Any] = None


def default_runs() -> List[RunConfig]:
    """Campagne volontairement variée mais pas énorme."""
    return [
        # LightGBM : reproduire/varier le socle Laurent sans tune aléatoire.
        RunConfig("C01_lgbm_laurent_like", "lgbm", params={
            "n_estimators": 800, "learning_rate": 0.05, "num_leaves": 63,
            "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
        }),
        RunConfig("C02_lgbm_reg", "lgbm", params={
            "n_estimators": 1200, "learning_rate": 0.03, "num_leaves": 63,
            "min_child_samples": 80, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 8.0,
        }),
        RunConfig("C03_lgbm_deep_leaves", "lgbm", params={
            "n_estimators": 1000, "learning_rate": 0.035, "num_leaves": 127,
            "min_child_samples": 50, "subsample": 0.8, "colsample_bytree": 0.75, "reg_lambda": 5.0,
        }),
        RunConfig("C04_lgbm_p5_net", "lgbm", use_net=True, params={
            "n_estimators": 900, "learning_rate": 0.04, "num_leaves": 63,
            "min_child_samples": 50, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 5.0,
        }),
        RunConfig("C05_lgbm_source30", "lgbm", source_top=30, params={
            "n_estimators": 900, "learning_rate": 0.04, "num_leaves": 63,
            "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 4.0,
        }),

        # Stacking texte TF-IDF OOF, dans l'esprit Laurent mais avec params variants.
        RunConfig("C06_lgbm_stack_text", "lgbm", add_text_proba=True, params={
            "n_estimators": 1000, "learning_rate": 0.035, "num_leaves": 63,
            "min_child_samples": 50, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 5.0,
        }),
        RunConfig("C07_lgbm_stack_text_p5", "lgbm", use_net=True, add_text_proba=True, params={
            "n_estimators": 1000, "learning_rate": 0.035, "num_leaves": 63,
            "min_child_samples": 50, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 5.0,
        }),

        # Early fusion SVD : une version texte dense, plus proche de nos essais.
        RunConfig("C08_lgbm_svd100", "lgbm", add_svd_dim=100, params={
            "n_estimators": 900, "learning_rate": 0.035, "num_leaves": 63,
            "min_child_samples": 80, "subsample": 0.85, "colsample_bytree": 0.75, "reg_lambda": 8.0,
        }),
        RunConfig("C09_lgbm_svd200", "lgbm", add_svd_dim=200, params={
            "n_estimators": 900, "learning_rate": 0.035, "num_leaves": 63,
            "min_child_samples": 80, "subsample": 0.85, "colsample_bytree": 0.75, "reg_lambda": 8.0,
        }),

        # CatBoost : peut mieux exploiter interactions et source catégorie.
        RunConfig("C10_catboost_useragg", "catboost", include_source_cat=True, params={
            "iterations": 1800, "learning_rate": 0.035, "depth": 6,
            "l2_leaf_reg": 8.0, "random_strength": 1.0, "bagging_temperature": 0.5,
        }),
        RunConfig("C11_catboost_reg", "catboost", include_source_cat=True, params={
            "iterations": 2200, "learning_rate": 0.025, "depth": 5,
            "l2_leaf_reg": 12.0, "random_strength": 1.5, "bagging_temperature": 0.8,
        }),
        RunConfig("C12_catboost_stack_text", "catboost", include_source_cat=True, add_text_proba=True, params={
            "iterations": 1800, "learning_rate": 0.03, "depth": 6,
            "l2_leaf_reg": 10.0, "random_strength": 1.2, "bagging_temperature": 0.6,
        }),

        # MLP : différente inductive bias, surtout utile si blend diversifié.
        RunConfig("C13_mlp_useragg", "mlp", params={
            "hidden_layer_sizes": (256, 64), "alpha": 1e-3, "learning_rate_init": 1e-3, "max_iter": 120,
        }),
        RunConfig("C14_mlp_stack_text", "mlp", add_text_proba=True, params={
            "hidden_layer_sizes": (256, 64), "alpha": 1e-3, "learning_rate_init": 8e-4, "max_iter": 120,
        }),
        RunConfig("C15_mlp_svd100", "mlp", add_svd_dim=100, params={
            "hidden_layer_sizes": (256, 64), "alpha": 2e-3, "learning_rate_init": 8e-4, "max_iter": 120,
        }),
    ]


# ---------------------------------------------------------------------------
# Model factories
# ---------------------------------------------------------------------------
def fit_predict_model(model_type: str, params: Dict[str, Any], X_tr, y_tr, X_va=None, sample_weight=None, seed=42, cat_cols=None):
    params = params or {}
    if model_type == "lgbm":
        if HAS_LGBM:
            from lightgbm import LGBMClassifier
            model = LGBMClassifier(
                n_estimators=params.get("n_estimators", 800),
                learning_rate=params.get("learning_rate", 0.05),
                num_leaves=params.get("num_leaves", 63),
                min_child_samples=params.get("min_child_samples", 20),
                subsample=params.get("subsample", 0.8), subsample_freq=1,
                colsample_bytree=params.get("colsample_bytree", 0.8),
                reg_lambda=params.get("reg_lambda", 1.0),
                random_state=seed,
                n_jobs=params.get("n_jobs", 4),
                verbosity=-1,
            )
            model.fit(np.asarray(X_tr, dtype=np.float32), y_tr, sample_weight=sample_weight)
            return model
        elif HAS_SKLEARN:
            from sklearn.ensemble import HistGradientBoostingClassifier
            model = HistGradientBoostingClassifier(
                max_iter=params.get("n_estimators", 500),
                learning_rate=params.get("learning_rate", 0.05),
                max_leaf_nodes=params.get("num_leaves", 31),
                min_samples_leaf=params.get("min_child_samples", 20),
                l2_regularization=params.get("reg_lambda", 0.0),
                random_state=seed,
            )
            model.fit(np.asarray(X_tr, dtype=np.float32), y_tr, sample_weight=sample_weight)
            return model
        raise RuntimeError("lgbm requested but neither lightgbm nor sklearn HGB is available")

    if model_type == "catboost":
        if not HAS_CATBOOST:
            raise RuntimeError("catboost is not installed")
        from catboost import CatBoostClassifier, Pool
        cat_cols = cat_cols or []
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Accuracy",
            iterations=params.get("iterations", 1800),
            learning_rate=params.get("learning_rate", 0.035),
            depth=params.get("depth", 6),
            l2_leaf_reg=params.get("l2_leaf_reg", 8.0),
            random_seed=seed,
            random_strength=params.get("random_strength", 1.0),
            bagging_temperature=params.get("bagging_temperature", 0.5),
            allow_writing_files=False,
            verbose=False,
        )
        pool = Pool(X_tr, y_tr, cat_features=cat_cols, weight=sample_weight)
        model.fit(pool, verbose=False)
        return model

    if model_type == "mlp":
        if not HAS_SKLEARN:
            raise RuntimeError("sklearn is not installed")
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        # Le MLP sklearn ne supporte pas sample_weight partout selon versions.
        # On ignore sample_weight pour préserver compatibilité.
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=params.get("hidden_layer_sizes", (256, 64)),
                alpha=params.get("alpha", 1e-3),
                learning_rate_init=params.get("learning_rate_init", 1e-3),
                max_iter=params.get("max_iter", 120),
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=12,
                random_state=seed,
                verbose=False,
            )),
        ])
        model.fit(np.asarray(X_tr, dtype=np.float32), y_tr)
        return model

    if model_type == "logreg":
        if not HAS_SKLEARN:
            raise RuntimeError("sklearn is not installed")
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=params.get("C", 1.0), max_iter=1000, class_weight="balanced")),
        ])
        model.fit(np.asarray(X_tr, dtype=np.float32), y_tr, clf__sample_weight=sample_weight)
        return model

    raise ValueError(f"unknown model_type={model_type}")


def predict_model(model_type: str, model, X, cat_cols=None):
    if model_type == "catboost":
        from catboost import Pool
        return model.predict_proba(Pool(X, cat_features=cat_cols or []))[:, 1]
    return model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]


def prepare_X(fb: FeatureBuilder, cfg: RunConfig):
    Xtr, Xte, info = fb.make_meta(
        user_agg=cfg.user_agg,
        use_net=cfg.use_net,
        source_top=cfg.source_top,
        include_source_cat=cfg.include_source_cat,
    )
    cat_cols = info["cat_cols"]

    # Ajout proba texte OOF/test.
    if cfg.add_text_proba:
        txt_oof, txt_test = fb.text_oof_test(kind="tfidf", n_splits=cfg.n_splits)
        Xtr = Xtr.copy(); Xte = Xte.copy()
        Xtr["text_tfidf_oof_proba"] = txt_oof.astype(np.float32)
        Xte["text_tfidf_test_proba"] = txt_test.astype(np.float32)
        # Align column name for train/test.
        Xte = Xte.rename(columns={"text_tfidf_test_proba": "text_tfidf_oof_proba"})
        info["add_text_proba"] = True

    # Ajout SVD OOF/test.
    if cfg.add_svd_dim and cfg.add_svd_dim > 0:
        Eoof, Etest = fb.svd_oof_test(dim=cfg.add_svd_dim, method=cfg.add_svd_method, n_splits=cfg.n_splits)
        cols = [f"svd{cfg.add_svd_dim}_{i:03d}" for i in range(cfg.add_svd_dim)]
        Eoof_df = pd.DataFrame(Eoof, columns=cols, index=Xtr.index)
        Etest_df = pd.DataFrame(Etest, columns=cols, index=Xte.index)
        Xtr = pd.concat([Xtr, Eoof_df], axis=1)
        Xte = pd.concat([Xte, Etest_df], axis=1)
        info["add_svd_dim"] = cfg.add_svd_dim

    return Xtr, Xte, cat_cols, info


def run_one(cfg: RunConfig, fb: FeatureBuilder, out_dir: Path, force: bool = False):
    run_dir = ensure_dir(out_dir / "runs" / cfg.run_id)
    done_path = run_dir / "DONE"
    if done_path.exists() and not force:
        print(f"[skip] {cfg.run_id} already DONE")
        return None

    print("\n" + "=" * 110)
    print(f"[run] {cfg.run_id}")
    print("=" * 110)
    save_json(run_dir / "config.json", asdict(cfg))

    try:
        Xtr, Xte, cat_cols, feat_info = prepare_X(fb, cfg)
        save_json(run_dir / "feature_info.json", feat_info)
        y = fb.y
        folds = fb.group_folds(cfg.n_splits)
        oof = np.zeros(len(y), dtype=float)
        fold_rows = []

        for fold, (tr_idx, va_idx) in enumerate(folds, start=1):
            print(f"[fold {fold}/{cfg.n_splits}] {cfg.run_id}")
            model = fit_predict_model(
                cfg.model_type,
                cfg.params or {},
                Xtr.iloc[tr_idx],
                y[tr_idx],
                Xtr.iloc[va_idx],
                sample_weight=fb.sample_weight[tr_idx],
                seed=cfg.seed + fold,
                cat_cols=cat_cols,
            )
            p_va = predict_model(cfg.model_type, model, Xtr.iloc[va_idx], cat_cols=cat_cols)
            oof[va_idx] = p_va
            row = {
                "run_id": cfg.run_id,
                "fold": fold,
                "acc_05_raw": accuracy(y[va_idx], p_va > 0.5),
                "logloss_raw": logloss(y[va_idx], p_va),
            }
            fold_rows.append(row)
            print(f"  acc_raw@0.5={row['acc_05_raw']:.5f} logloss={row['logloss_raw']:.5f}")

        # Lissage user sur OOF + calibration.
        oof_smooth = smooth_by_user(oof, fb.groups)
        th, acc_cal = best_threshold(y, oof_smooth)
        acc05_raw = accuracy(y, oof > 0.5)
        acc05_smooth = accuracy(y, oof_smooth > 0.5)
        ll_raw = logloss(y, oof)
        ll_smooth = logloss(y, oof_smooth)

        print(f"[oof] raw@0.5={acc05_raw:.5f} smooth@0.5={acc05_smooth:.5f} cal@{th:.3f}={acc_cal:.5f}")

        # Final train full + test prediction.
        print("[final] fitting on full train")
        final_model = fit_predict_model(
            cfg.model_type,
            cfg.params or {},
            Xtr,
            y,
            None,
            sample_weight=fb.sample_weight,
            seed=cfg.seed,
            cat_cols=cat_cols,
        )
        p_test_raw = predict_model(cfg.model_type, final_model, Xte, cat_cols=cat_cols)
        p_test_smooth = smooth_by_user(p_test_raw, fb.test_groups)

        proba_df = pd.DataFrame({
            "ID": fb.ids_test,
            "user_key": fb.test_groups,
            "proba_raw": p_test_raw,
            "proba_final_deploy": p_test_smooth,
            "threshold": th,
            "Prediction_05": (p_test_smooth > 0.5).astype(int),
            "Prediction": (p_test_smooth > th).astype(int),
        })
        proba_df.to_csv(run_dir / "probabilities.csv", index=False)
        proba_df[["ID", "Prediction"]].to_csv(run_dir / "submission.csv", index=False)
        proba_df[["ID", "Prediction_05"]].rename(columns={"Prediction_05": "Prediction"}).to_csv(run_dir / "submission_05.csv", index=False)

        oof_df = pd.DataFrame({
            "ID": fb.df_train["challenge_id"].values,
            "user_key": fb.groups,
            "y_true": y,
            "proba_raw": oof,
            "proba_final_deploy": oof_smooth,
            "threshold": th,
            "Prediction_05": (oof_smooth > 0.5).astype(int),
            "Prediction": (oof_smooth > th).astype(int),
        })
        oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(run_dir / "fold_results.csv", index=False)

        row = {
            "timestamp": now(),
            "run_id": cfg.run_id,
            "model_type": cfg.model_type,
            "status": "OK",
            "oof_acc_raw_05": acc05_raw,
            "oof_acc_smooth_05": acc05_smooth,
            "oof_acc_smooth_cal": acc_cal,
            "oof_threshold": th,
            "oof_logloss_raw": ll_raw,
            "oof_logloss_smooth": ll_smooth,
            "test_positive_rate": float(proba_df["Prediction"].mean()),
            "test_positive_rate_05": float(proba_df["Prediction_05"].mean()),
            "submission": str(run_dir / "submission.csv"),
            "probabilities": str(run_dir / "probabilities.csv"),
            **{f"cfg_{k}": v for k, v in asdict(cfg).items() if k != "params"},
            "params_json": json.dumps(cfg.params or {}, ensure_ascii=False),
        }
        save_json(run_dir / "result.json", row)
        append_csv(out_dir / "global_results.csv", row)
        done_path.write_text(now(), encoding="utf-8")
        return row

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        (run_dir / "FAILED").write_text(tb, encoding="utf-8")
        row = {
            "timestamp": now(),
            "run_id": cfg.run_id,
            "model_type": cfg.model_type,
            "status": "FAILED",
            "error": repr(e),
        }
        append_csv(out_dir / "global_results.csv", row)
        print(tb)
        return row


# ---------------------------------------------------------------------------
# Blend generation from campaign + Laurent + external old models
# ---------------------------------------------------------------------------
def find_prob(root: Path, candidates: List[str]) -> Optional[Path]:
    probs = [p for p in root.rglob("probabilities.csv") if "campaign_user_level_v1" not in str(p)]
    for cand in candidates:
        exact = [p for p in probs if p.parent.name == cand or cand in str(p)]
        if exact:
            return sorted(exact, key=lambda p: len(str(p)))[0]
    return None


def choose_proba_col(df: pd.DataFrame) -> str:
    for c in ["proba_final_deploy", "proba_blend", "proba_1", "proba_influencer", "proba", "score"]:
        if c in df.columns:
            return c
    nums = [c for c in df.columns if c not in {"ID", "Prediction", "user_key"} and pd.api.types.is_numeric_dtype(df[c])]
    if not nums:
        raise ValueError(f"no proba column in columns={list(df.columns)}")
    return nums[0]


def load_prob(path: Path, name: str):
    df = pd.read_csv(path)
    id_col = "ID" if "ID" in df.columns else "challenge_id"
    col = choose_proba_col(df)
    return pd.DataFrame({"ID": df[id_col].astype(str), name: pd.to_numeric(df[col])}), {"path": str(path), "col": col}


def make_blends_after_campaign(root: Path, out_dir: Path, threshold: Optional[float] = None, top_n_campaign: int = 5):
    """Crée quelques blends exploitables après la campagne."""
    blend_dir = ensure_dir(out_dir / "blends")
    rows = []
    sources = {}
    infos = {}

    # Laurent source.
    lp = root / "laurent_user_pipeline_csv_v1" / "res_code_laurent_v1" / "probabilities.csv"
    if lp.exists():
        sources["LAURENT"], infos["LAURENT"] = load_prob(lp, "LAURENT")
    else:
        print("[blend] Laurent probabilities not found; skip blends")
        return

    # threshold from Laurent probabilities if possible.
    if threshold is None:
        ldf_raw = pd.read_csv(lp)
        threshold = float(ldf_raw["threshold"].iloc[0]) if "threshold" in ldf_raw.columns else 0.55

    # top campaign by OOF.
    gr = out_dir / "global_results.csv"
    if gr.exists():
        gres = pd.read_csv(gr)
        ok = gres[gres["status"].eq("OK")].copy()
        ok = ok.sort_values("oof_acc_smooth_cal", ascending=False).head(top_n_campaign)
        for _, r in ok.iterrows():
            key = str(r["run_id"])
            p = out_dir / "runs" / key / "probabilities.csv"
            if p.exists():
                sources[key], infos[key] = load_prob(p, key)

    # external old CAM (useful from last submit wave)
    cam = find_prob(root, ["SWEEP_CAM_Y11bal_meta256_head512_lr5e6_headlr5e4_freeze1"])
    if cam:
        sources["CAM"] , infos["CAM"] = load_prob(cam, "CAM")

    # Build base frame.
    base = sources["LAURENT"].copy()
    for k, df in list(sources.items()):
        if k == "LAURENT":
            continue
        base = base.merge(df, on="ID", how="inner", validate="one_to_one")

    # Candidate blends. Dynamically use top campaign keys.
    camp_keys = [k for k in sources if k.startswith("C")]
    blend_specs = {}
    for k in camp_keys[:5]:
        blend_specs[f"B_L90_{k}10"] = {"LAURENT": 0.90, k: 0.10}
        blend_specs[f"B_L85_{k}15"] = {"LAURENT": 0.85, k: 0.15}
    if "CAM" in sources:
        blend_specs["B_L90_CAM10"] = {"LAURENT": 0.90, "CAM": 0.10}
        if camp_keys:
            blend_specs[f"B_L84_{camp_keys[0]}08_CAM08"] = {"LAURENT": 0.84, camp_keys[0]: 0.08, "CAM": 0.08}
            if len(camp_keys) > 1:
                blend_specs[f"B_L82_{camp_keys[0]}08_{camp_keys[1]}05_CAM05"] = {"LAURENT": 0.82, camp_keys[0]: 0.08, camp_keys[1]: 0.05, "CAM": 0.05}

    for name, w in blend_specs.items():
        total = sum(w.values())
        w = {k: v / total for k, v in w.items()}
        p = np.zeros(len(base))
        for k, wk in w.items():
            p += wk * base[k].values
        run_dir = ensure_dir(blend_dir / name)
        pdf = pd.DataFrame({"ID": base["ID"], "proba_blend": p, "threshold": threshold})
        pdf["Prediction"] = (pdf["proba_blend"] > threshold).astype(int)
        pdf.to_csv(run_dir / "probabilities.csv", index=False)
        pdf[["ID", "Prediction"]].to_csv(run_dir / "submission.csv", index=False)
        save_json(run_dir / "blend_config.json", {"weights": w, "threshold": threshold, "sources": infos})
        rows.append({"run_id": name, "kind": "blend", "submission": str(run_dir / "submission.csv"), "weights": json.dumps(w), "positive_rate": float(pdf["Prediction"].mean())})

    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "blend_results.csv", index=False)
        print(f"[blend] wrote {len(rows)} blends -> {out_dir / 'blend_results.csv'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=".")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, default="campaign_user_level_v1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", nargs="*", default=None, help="run_ids à exécuter")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--make-blends", action="store_true", default=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--list-runs", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    data_dir = (root / args.data_dir).resolve()
    out_dir = ensure_dir((root / args.out_dir).resolve())

    runs = default_runs()
    for r in runs:
        r.seed = args.seed
        if r.params is None:
            r.params = {}

    if args.list_runs:
        for r in runs:
            print(r.run_id, r.model_type, r.params)
        return

    if args.only:
        wanted = set(args.only)
        missing = wanted - {r.run_id for r in runs}
        if missing:
            print(f"[warn] unknown requested runs: {sorted(missing)}")
        runs = [r for r in runs if r.run_id in wanted]

    print("=" * 110)
    print("CAMPAIGN USER LEVEL V1")
    print(f"root={root}")
    print(f"data_dir={data_dir}")
    print(f"out_dir={out_dir}")
    print(f"deps: lightgbm={HAS_LGBM} catboost={HAS_CATBOOST} sklearn={HAS_SKLEARN}")
    print(f"n_runs={len(runs)}")
    print("=" * 110)

    save_json(out_dir / "campaign_config.json", {
        "timestamp": now(),
        "root": str(root),
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "deps": {"lightgbm": HAS_LGBM, "catboost": HAS_CATBOOST, "sklearn": HAS_SKLEARN},
        "runs": [asdict(r) for r in runs],
    })

    fb = FeatureBuilder(root=root, data_dir=data_dir, out_dir=out_dir, seed=args.seed, verbose=True)
    fb.load()

    if not args.skip_train:
        for i, cfg in enumerate(runs, start=1):
            print(f"\n########## {i}/{len(runs)} {cfg.run_id} ##########")
            run_one(cfg, fb, out_dir, force=args.force)

    if args.make_blends:
        make_blends_after_campaign(root=root, out_dir=out_dir)

    print("\nDone.")
    print(f"Results: {out_dir / 'global_results.csv'}")


if __name__ == "__main__":
    main()
