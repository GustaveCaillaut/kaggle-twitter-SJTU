#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_stacking_submissions.py

Stacking propre pour les modèles tabulaires, avec option de blend final avec un modèle deep/ensemble
qui n'a pas forcément de OOF.

Usage prévu :
1) Modifier uniquement la section "À MODIFIER" en haut.
2) Lancer :

    python make_stacking_submissions.py

Le script cherche automatiquement :
- oof_predictions.csv pour entraîner le meta-model ;
- probabilities.csv pour prédire le test.

Important :
- Pour faire du vrai stacking, les modèles dans "oof_models" doivent avoir oof_predictions.csv.
- Les modèles deep actuels n'ont généralement PAS de OOF. On peut quand même les mettre dans
  "test_only_blend" pour faire un blend final après le stacking tabulaire.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ============================================================
# À MODIFIER
# ============================================================

# Mets ici les racines où chercher les runs.
# Le script cherche récursivement les probabilities.csv et oof_predictions.csv.
SEARCH_ROOTS = [
    "outputs_tabular/runs",
    "outputs_manual_ensembles",
    "runsDeep",
    ".",
]

OUTPUT_DIR = "outputs_stacking"

# Si un même run_id existe plusieurs fois dans plusieurs dossiers.
# "newest" garde le fichier le plus récent.
# "first" garde le premier trouvé.
DUPLICATE_POLICY = "newest"

# Seuil de prédiction standard.
THRESHOLD = 0.5

# Définitions des stackings.
#
# Champs :
#   oof_models:
#       modèles avec oof_predictions.csv + probabilities.csv.
#
#   meta_model:
#       "logreg" ou "average".
#
#   feature_transform:
#       "raw"       : proba p
#       "logit"     : logit(p)
#       "raw_logit" : concat [p, logit(p)]
#
#   C, class_weight:
#       params LogisticRegression.
#
#   test_only_blend:
#       optionnel. Permet de mélanger la proba du stacking avec des modèles qui
#       n'ont que probabilities.csv, typiquement E_y26_y11_y17_equal.
#
#       Exemple :
#       "test_only_blend": {
#           "models": ["E_y26_y11_y17_equal"],
#           "weights": [1.0],
#           "stack_weight": 0.5,
#           "test_only_weight": 0.5,
#       }
#
STACKS = {
    # Stack simple des deux meilleurs CatBoost Kaggle.
    "S_cb_safe_aggr_logreg": {
        "oof_models": [
            "TAB_CB_v3_safe_depth6",
            "TAB_CB_v3_aggressive_depth6",
        ],
        "meta_model": "logreg",
        "feature_transform": "raw",
        "C": 1.0,
        "class_weight": None,
    },

    # Stack tabulaire plus diversifié.
    "S_tab_all_logreg": {
        "oof_models": [
            "TAB_CB_v3_safe_depth8_reg",
            "TAB_CB_v3_safe_depth6",
            "TAB_CB_v3_aggressive_depth6",
            "TAB_LGBM_v3_aggressive",
        ],
        "meta_model": "logreg",
        "feature_transform": "raw",
        "C": 0.5,
        "class_weight": None,
    },

    # Variante avec logit(p), parfois meilleure pour calibrer des probabilités.
    "S_tab_all_raw_logit_logreg": {
        "oof_models": [
            "TAB_CB_v3_safe_depth8_reg",
            "TAB_CB_v3_safe_depth6",
            "TAB_CB_v3_aggressive_depth6",
            "TAB_LGBM_v3_aggressive",
        ],
        "meta_model": "logreg",
        "feature_transform": "raw_logit",
        "C": 0.25,
        "class_weight": None,
    },

    # Stacking tabulaire puis blend 50/50 avec le meilleur ensemble deep.
    "S_tab_all_logreg_deep50": {
        "oof_models": [
            "TAB_CB_v3_safe_depth8_reg",
            "TAB_CB_v3_safe_depth6",
            "TAB_CB_v3_aggressive_depth6",
            "TAB_LGBM_v3_aggressive",
        ],
        "meta_model": "logreg",
        "feature_transform": "raw",
        "C": 0.5,
        "class_weight": None,
        "test_only_blend": {
            "models": ["E_y26_y11_y17_equal"],
            "weights": [1.0],
            "stack_weight": 0.5,
            "test_only_weight": 0.5,
        },
    },

    # Variante plus orientée deep, parce que les poids 40/60 et 50/50 étaient bons.
    "S_tab_all_logreg_deep60": {
        "oof_models": [
            "TAB_CB_v3_safe_depth8_reg",
            "TAB_CB_v3_safe_depth6",
            "TAB_CB_v3_aggressive_depth6",
            "TAB_LGBM_v3_aggressive",
        ],
        "meta_model": "logreg",
        "feature_transform": "raw",
        "C": 0.5,
        "class_weight": None,
        "test_only_blend": {
            "models": ["E_y26_y11_y17_equal"],
            "weights": [1.0],
            "stack_weight": 0.4,
            "test_only_weight": 0.6,
        },
    },

    # Stack simple safe/aggressive puis blend avec deep.
    "S_cb_safe_aggr_logreg_deep50": {
        "oof_models": [
            "TAB_CB_v3_safe_depth6",
            "TAB_CB_v3_aggressive_depth6",
        ],
        "meta_model": "logreg",
        "feature_transform": "raw",
        "C": 1.0,
        "class_weight": None,
        "test_only_blend": {
            "models": ["E_y26_y11_y17_equal"],
            "weights": [1.0],
            "stack_weight": 0.5,
            "test_only_weight": 0.5,
        },
    },
}


# ============================================================
# Recherche des fichiers
# ============================================================

def is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


def find_files(search_roots: List[str], output_dir: str) -> Dict[str, Dict[str, Path]]:
    """
    Retourne :
        index[run_id]["probabilities"] = path
        index[run_id]["oof"] = path
    """
    output_path = Path(output_dir).resolve()
    index: Dict[str, Dict[str, Path]] = {}

    for root in search_roots:
        root_path = Path(root)
        if not root_path.exists():
            continue

        for p in root_path.rglob("*"):
            if not p.is_file():
                continue
            if p.name not in {"probabilities.csv", "oof_predictions.csv"}:
                continue

            try:
                if output_path in p.resolve().parents:
                    continue
            except Exception:
                pass

            run_id = p.parent.name
            kind = "probabilities" if p.name == "probabilities.csv" else "oof"

            if run_id not in index:
                index[run_id] = {}

            if kind in index[run_id]:
                old = index[run_id][kind]
                if DUPLICATE_POLICY == "newest":
                    try:
                        chosen = p if p.stat().st_mtime > old.stat().st_mtime else old
                    except Exception:
                        chosen = old
                    if chosen != old:
                        print(f"[warning] duplicate {kind} for {run_id}: replacing")
                        print(f"          old: {old}")
                        print(f"          new: {p}")
                        index[run_id][kind] = p
                else:
                    print(f"[warning] duplicate {kind} for {run_id}: keeping {old}, ignoring {p}")
            else:
                index[run_id][kind] = p

    return dict(sorted(index.items()))


def resolve_code(code: str, index: Dict[str, Dict[str, Path]], required_kind: str) -> Tuple[str, Path]:
    """
    Résout "Y26" ou "TAB_CB..." vers un fichier.

    required_kind:
        "probabilities" ou "oof"
    """
    code = str(code).strip()

    candidates = []

    if code in index and required_kind in index[code]:
        return code, index[code][required_kind]

    # Match préfixe propre.
    for run_id, files in index.items():
        if required_kind not in files:
            continue
        if run_id == code or run_id.startswith(code + "_"):
            candidates.append((run_id, files[required_kind]))

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        print(f"\n[ERROR] Code ambigu pour {required_kind}: {code}")
        for run_id, path in candidates:
            print(f"  {run_id} -> {path}")
        raise SystemExit(1)

    # Match substring unique.
    for run_id, files in index.items():
        if required_kind not in files:
            continue
        if code in run_id:
            candidates.append((run_id, files[required_kind]))

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        print(f"\n[ERROR] Code ambigu par substring pour {required_kind}: {code}")
        for run_id, path in candidates:
            print(f"  {run_id} -> {path}")
        raise SystemExit(1)

    print(f"\n[ERROR] Aucun fichier {required_kind} trouvé pour code: {code}")
    print("Runs disponibles avec ce fichier :")
    for run_id, files in index.items():
        if required_kind in files:
            print(f"  {run_id:55s} {files[required_kind]}")
    raise SystemExit(1)


# ============================================================
# Lecture / alignement
# ============================================================

def read_oof(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"proba_1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    if "index" not in df.columns:
        df["index"] = np.arange(len(df))

    if "y_true" not in df.columns:
        raise ValueError(f"{path} must contain y_true for stacking.")

    out = df[["index", "y_true", "proba_1"]].copy()
    out["index"] = out["index"].astype(int)
    out["y_true"] = out["y_true"].astype(int)
    out["proba_1"] = pd.to_numeric(out["proba_1"], errors="raise")
    return out


def read_test_probs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"ID", "proba_1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    out = df[["ID", "proba_1"]].copy()
    out["ID"] = out["ID"].astype(str)
    out["proba_1"] = pd.to_numeric(out["proba_1"], errors="raise")
    return out


def build_oof_matrix(model_codes: List[str], index: Dict[str, Dict[str, Path]]) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[Path]]:
    resolved = [resolve_code(code, index, "oof") for code in model_codes]
    run_ids = [r for r, _ in resolved]
    paths = [p for _, p in resolved]

    dfs = []
    for run_id, path in zip(run_ids, paths):
        df = read_oof(path).rename(columns={"proba_1": run_id})
        dfs.append(df)

    base = dfs[0][["index", "y_true"]].copy().sort_values("index").reset_index(drop=True)
    y = base["y_true"].to_numpy(dtype=int)

    X_parts = []
    for run_id, df in zip(run_ids, dfs):
        aligned = df.set_index("index").reindex(base["index"])
        if aligned[run_id].isna().any():
            raise ValueError(f"Missing OOF rows for {run_id}")
        if not np.array_equal(aligned["y_true"].to_numpy(dtype=int), y):
            raise ValueError(f"y_true mismatch for {run_id}")
        X_parts.append(aligned[run_id].to_numpy(dtype=float))

    X = pd.DataFrame({run_id: arr for run_id, arr in zip(run_ids, X_parts)})
    return X, y, run_ids, paths


def build_test_matrix(model_codes: List[str], index: Dict[str, Dict[str, Path]]) -> Tuple[pd.DataFrame, List[str], List[Path], pd.Series]:
    resolved = [resolve_code(code, index, "probabilities") for code in model_codes]
    run_ids = [r for r, _ in resolved]
    paths = [p for _, p in resolved]

    dfs = []
    for run_id, path in zip(run_ids, paths):
        df = read_test_probs(path).rename(columns={"proba_1": run_id})
        dfs.append(df)

    base_ids = dfs[0]["ID"].astype(str).reset_index(drop=True)

    X_parts = []
    for run_id, df in zip(run_ids, dfs):
        aligned = df.set_index("ID").reindex(base_ids)
        if aligned[run_id].isna().any():
            missing = aligned[aligned[run_id].isna()].index[:10].tolist()
            raise ValueError(f"Missing test IDs for {run_id}: {missing}")
        X_parts.append(aligned[run_id].to_numpy(dtype=float))

    X = pd.DataFrame({run_id: arr for run_id, arr in zip(run_ids, X_parts)})
    return X, run_ids, paths, base_ids


# ============================================================
# Meta-features / model
# ============================================================

def clip_p(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return np.clip(p, eps, 1.0 - eps)


def logit(p: np.ndarray) -> np.ndarray:
    p = clip_p(p)
    return np.log(p / (1.0 - p))


def transform_features(X: pd.DataFrame, transform: str) -> pd.DataFrame:
    transform = transform.lower()

    if transform == "raw":
        return X.copy()

    if transform == "logit":
        return pd.DataFrame(
            {f"logit__{c}": logit(X[c].to_numpy(dtype=float)) for c in X.columns},
            index=X.index,
        )

    if transform == "raw_logit":
        out = X.copy()
        for c in X.columns:
            out[f"logit__{c}"] = logit(X[c].to_numpy(dtype=float))
        return out

    raise ValueError(f"Unknown feature_transform: {transform}")


def make_meta_model(spec: Dict[str, Any]):
    meta_model = spec.get("meta_model", "logreg").lower()

    if meta_model == "logreg":
        C = spec.get("C", 1.0)
        class_weight = spec.get("class_weight", None)
        return Pipeline([
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(
                C=C,
                class_weight=class_weight,
                solver="lbfgs",
                max_iter=2000,
                random_state=42,
            )),
        ])

    if meta_model == "average":
        return None

    raise ValueError(f"Unknown meta_model: {meta_model}")


def weighted_average_matrix(X: pd.DataFrame, weights: Optional[List[float]] = None) -> np.ndarray:
    arr = X.to_numpy(dtype=float)
    if weights is None:
        w = np.ones(arr.shape[1], dtype=float) / arr.shape[1]
    else:
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
    return arr @ w


def best_threshold_by_accuracy(y_true: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    qs = np.linspace(0.005, 0.995, 300)
    thresholds = np.unique(np.quantile(p, qs))

    best_t = THRESHOLD
    best_acc = accuracy_score(y_true, (p >= THRESHOLD).astype(int))

    for t in thresholds:
        acc = accuracy_score(y_true, (p >= t).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)

    return best_t, float(best_acc)


def fit_predict_stack(spec: Dict[str, Any], X_oof_raw: pd.DataFrame, y: np.ndarray, X_test_raw: pd.DataFrame):
    transform = spec.get("feature_transform", "raw")
    meta_model_type = spec.get("meta_model", "logreg").lower()

    X_oof = transform_features(X_oof_raw, transform)
    X_test = transform_features(X_test_raw, transform)

    if meta_model_type == "average":
        p_oof = weighted_average_matrix(X_oof_raw, spec.get("weights", None))
        p_test = weighted_average_matrix(X_test_raw, spec.get("weights", None))
        model = None
        return p_oof, p_test, model, list(X_oof_raw.columns)

    model = make_meta_model(spec)

    # CV interne du meta-model sur les OOF features.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_cv = np.zeros(len(y), dtype=float)

    for tr_idx, va_idx in skf.split(X_oof, y):
        m = make_meta_model(spec)
        m.fit(X_oof.iloc[tr_idx], y[tr_idx])
        p_cv[va_idx] = m.predict_proba(X_oof.iloc[va_idx])[:, 1]

    # Fit final meta-model on all OOF.
    model.fit(X_oof, y)
    p_train_fit = model.predict_proba(X_oof)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    return p_cv, p_test, model, list(X_oof.columns)


def average_test_only_models(blend_spec: Dict[str, Any], index: Dict[str, Dict[str, Path]]) -> Tuple[np.ndarray, pd.Series, List[str], List[Path]]:
    models = blend_spec["models"]
    weights = blend_spec.get("weights", None)

    X_test, run_ids, paths, ids = build_test_matrix(models, index)
    p = weighted_average_matrix(X_test, weights)
    return p, ids, run_ids, paths


# ============================================================
# Run one stack
# ============================================================

def run_one_stack(name: str, spec: Dict[str, Any], index: Dict[str, Dict[str, Path]], output_dir: Path) -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print(f"[stack] {name}")
    print("=" * 100)

    oof_models = spec["oof_models"]

    X_oof_raw, y, oof_run_ids, oof_paths = build_oof_matrix(oof_models, index)
    X_test_raw, test_run_ids, test_paths, test_ids = build_test_matrix(oof_models, index)

    print("[oof models]")
    for code, run_id, path in zip(oof_models, oof_run_ids, oof_paths):
        print(f"  {code:30s} -> {run_id}")
        print(f"      oof: {path}")

    p_oof_stack, p_test_stack, meta_model, feature_names = fit_predict_stack(spec, X_oof_raw, y, X_test_raw)

    # Optional final test-only blend with deep ensemble or other models with only probabilities.
    final_p_oof_for_metrics = p_oof_stack
    p_test_final = p_test_stack

    test_only_info = None
    if "test_only_blend" in spec and spec["test_only_blend"] is not None:
        blend_spec = spec["test_only_blend"]
        p_test_extra, ids_extra, extra_run_ids, extra_paths = average_test_only_models(blend_spec, index)

        if not np.array_equal(test_ids.to_numpy(dtype=str), ids_extra.to_numpy(dtype=str)):
            raise ValueError("Test IDs mismatch between stack models and test_only_blend models.")

        stack_weight = float(blend_spec.get("stack_weight", 0.5))
        test_only_weight = float(blend_spec.get("test_only_weight", 0.5))
        s = stack_weight + test_only_weight
        stack_weight /= s
        test_only_weight /= s

        p_test_final = stack_weight * p_test_stack + test_only_weight * p_test_extra

        test_only_info = {
            "models": extra_run_ids,
            "paths": [str(p) for p in extra_paths],
            "stack_weight": stack_weight,
            "test_only_weight": test_only_weight,
        }

        print("[test-only blend]")
        print(f"  stack_weight={stack_weight:.3f}, test_only_weight={test_only_weight:.3f}")
        for run_id, path in zip(extra_run_ids, extra_paths):
            print(f"  extra: {run_id} -> {path}")

    # Metrics on stack OOF only. If there is a test-only blend without OOF, metrics do not include it.
    pred_05 = (p_oof_stack >= THRESHOLD).astype(int)
    acc_05 = accuracy_score(y, pred_05)
    bal_05 = balanced_accuracy_score(y, pred_05)
    ll = log_loss(y, clip_p(p_oof_stack))

    best_t, best_t_acc = best_threshold_by_accuracy(y, p_oof_stack)

    print("[OOF stack metrics]")
    print(f"  acc@0.5       = {acc_05:.6f}")
    print(f"  bal_acc@0.5   = {bal_05:.6f}")
    print(f"  logloss       = {ll:.6f}")
    print(f"  best_threshold= {best_t:.6f}")
    print(f"  best_t_acc    = {best_t_acc:.6f}")

    out_dir = output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save OOF predictions.
    oof_df = pd.DataFrame({
        "index": np.arange(len(y)),
        "y_true": y,
        "proba_1_stack_oof": p_oof_stack,
        "Prediction_05": pred_05,
        "Prediction_best_threshold": (p_oof_stack >= best_t).astype(int),
    })
    for c in X_oof_raw.columns:
        oof_df[f"base__{c}"] = X_oof_raw[c].to_numpy(dtype=float)
    oof_df.to_csv(out_dir / "stack_oof_predictions.csv", index=False)

    # Save test probabilities.
    prob_df = pd.DataFrame({
        "ID": test_ids,
        "proba_1": p_test_final,
        "proba_0": 1.0 - p_test_final,
        "Prediction": (p_test_final >= THRESHOLD).astype(int),
        "Prediction_oof_threshold": (p_test_final >= best_t).astype(int),
        "proba_1_stack_only": p_test_stack,
    })
    if "test_only_blend" in spec and spec["test_only_blend"] is not None:
        # Helpful for debugging.
        blend_spec = spec["test_only_blend"]
        p_test_extra, _, _, _ = average_test_only_models(blend_spec, index)
        prob_df["proba_1_test_only_blend"] = p_test_extra

    prob_path = out_dir / "probabilities.csv"
    sub_path = out_dir / "submission.csv"
    sub_t_path = out_dir / "submission_oof_threshold.csv"

    prob_df.to_csv(prob_path, index=False)
    prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)
    prob_df[["ID", "Prediction_oof_threshold"]].rename(
        columns={"Prediction_oof_threshold": "Prediction"}
    ).to_csv(sub_t_path, index=False)

    # Save meta-model.
    if meta_model is not None:
        joblib.dump(meta_model, out_dir / "meta_model.joblib")

        # Coefficients if logistic regression.
        try:
            clf = meta_model.named_steps["logreg"]
            coefs = clf.coef_.ravel()
            coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
            coef_df["abs_coef"] = coef_df["coef"].abs()
            coef_df = coef_df.sort_values("abs_coef", ascending=False)
            coef_df.to_csv(out_dir / "meta_coefficients.csv", index=False)
        except Exception:
            pass

    config = {
        "name": name,
        "spec": spec,
        "resolved_oof_models": oof_run_ids,
        "oof_paths": [str(p) for p in oof_paths],
        "test_paths": [str(p) for p in test_paths],
        "test_only_info": test_only_info,
        "feature_names": feature_names,
        "metrics_note": "OOF metrics are for the stack-only part. If test_only_blend is used, no OOF metric exists for the final blended prediction unless those models also have OOF.",
        "oof_acc_05": acc_05,
        "oof_bal_acc_05": bal_05,
        "oof_logloss": ll,
        "oof_best_threshold": best_t,
        "oof_best_threshold_acc": best_t_acc,
        "submission": str(sub_path),
        "submission_oof_threshold": str(sub_t_path),
        "probabilities": str(prob_path),
    }

    with open(out_dir / "stack_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, default=str)

    row = {
        "stack_name": name,
        "oof_acc_05": acc_05,
        "oof_bal_acc_05": bal_05,
        "oof_logloss": ll,
        "oof_best_threshold": best_t,
        "oof_best_threshold_acc": best_t_acc,
        "oof_models": " | ".join(oof_run_ids),
        "has_test_only_blend": "test_only_blend" in spec and spec["test_only_blend"] is not None,
        "submission": str(sub_path),
        "submission_oof_threshold": str(sub_t_path),
        "probabilities": str(prob_path),
    }

    print("[done]")
    print(f"  submission             : {sub_path}")
    print(f"  submission_oof_threshold: {sub_t_path}")
    print(f"  probabilities          : {prob_path}")

    return row


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--list", action="store_true", help="List discovered runs and quit.")
    p.add_argument("--only", nargs="*", default=None, help="Only build selected stacks.")
    p.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index = find_files(SEARCH_ROOTS, args.output_dir)

    if args.list:
        print("\nDiscovered runs:")
        for run_id, files in index.items():
            kinds = ", ".join(sorted(files.keys()))
            print(f"  {run_id:60s} [{kinds}]")
            for k, p in sorted(files.items()):
                print(f"      {k}: {p}")
        return

    stacks = STACKS
    if args.only:
        requested = set(args.only)
        missing = requested - set(STACKS.keys())
        if missing:
            print("[ERROR] Unknown stacks:", sorted(missing))
            print("Available:")
            for k in STACKS:
                print(" ", k)
            raise SystemExit(1)
        stacks = {k: v for k, v in STACKS.items() if k in requested}

    summary = []
    for name, spec in stacks.items():
        row = run_one_stack(name, spec, index, output_dir)
        summary.append(row)

    summary_path = output_dir / "stacking_summary.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)

    print("\n" + "=" * 100)
    print("[all done]")
    print(f"summary: {summary_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()
