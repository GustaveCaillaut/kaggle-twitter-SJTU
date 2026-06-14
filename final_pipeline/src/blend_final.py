# -*- coding: utf-8 -*-
"""Final blend used for the last submission.

This module reads the five per-model probability files and creates the final
`AVG_TOP3_866` submission. If all OOF files are available, the threshold is
re-calibrated on the user-level OOF blend; otherwise it falls back to the
weighted average of the source thresholds.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.model_registry import FINAL_WEIGHTS, MODEL_REGISTRY

RUN_NAME = "AVG_TOP3_866"

PROBA_TEST_PRIORITY = [
    "proba_final_deploy",
    "proba_smooth",
    "proba_blend",
    "proba_influencer",
    "proba_1",
    "proba",
    "probability",
    "pred_proba",
    "score",
    "proba_raw",
]

PROBA_OOF_PRIORITY = [
    "proba_final_deploy",
    "proba_final_deploy_mean",
    "proba_smooth",
    "proba_user",
    "proba_blend",
    "proba_oof",
    "oof_proba",
    "proba",
    "proba_1",
    "proba_raw",
    "pred_proba",
    "score",
]

Y_COL_PRIORITY = ["y_true", "target", "label", "Label", "y", "Y"]


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def choose_col(df: pd.DataFrame, priority, role: str, path: Path) -> str:
    for c in priority:
        if c in df.columns:
            return c
    numeric = [
        c for c in df.columns
        if c not in {"ID", "challenge_id", "Prediction", "Prediction_05", "index", "fold", "user_key", "row_key"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if len(numeric) == 1:
        return numeric[0]
    raise ValueError(
        f"Could not find the {role} column in {path}\n"
        f"Colonnes={list(df.columns)}\n"
        f"Numeric candidates={numeric}"
    )


def get_id_col(df: pd.DataFrame, path: Path) -> str:
    for c in ["ID", "challenge_id", "id"]:
        if c in df.columns:
            return c
    raise ValueError(f"Aucune colonne ID/challenge_id dans {path}. Colonnes={list(df.columns)}")


def get_y_col(df: pd.DataFrame) -> Optional[str]:
    for c in Y_COL_PRIORITY:
        if c in df.columns:
            return c
    return None


def find_threshold_in_json(obj) -> Optional[float]:
    if isinstance(obj, dict):
        for k in ["threshold", "calibrated_threshold", "deploy_threshold", "threshold_smooth", "best_threshold"]:
            if k in obj:
                try:
                    return float(obj[k])
                except Exception:
                    pass
        for v in obj.values():
            t = find_threshold_in_json(v)
            if t is not None:
                return t
    elif isinstance(obj, list):
        for v in obj:
            t = find_threshold_in_json(v)
            if t is not None:
                return t
    return None


def infer_threshold(prob_path: Path, df: pd.DataFrame) -> float:
    if "threshold" in df.columns and df["threshold"].notna().any():
        try:
            return float(df["threshold"].dropna().iloc[0])
        except Exception:
            pass
    for name in ["result.json", "blend_config.json", "fusion_config.json", "bundle.json", "cv_results.json"]:
        t = find_threshold_in_json(read_json(prob_path.parent / name))
        if t is not None:
            return t
    return 0.5


def find_oof_path(prob_path: Path) -> Optional[Path]:
    for name in ["oof_predictions.csv", "oof_user_predictions.csv", "stack_oof_predictions.csv"]:
        p = prob_path.parent / name
        if p.exists():
            return p
    return None


def source_probability_path(out_dir: str | Path, model_key: str) -> Path:
    spec = MODEL_REGISTRY[model_key]
    return Path(out_dir).resolve() / spec["output_subdir"] / "runs" / spec["run_id"] / "probabilities.csv"


def load_test_source(out_dir: str | Path, key: str) -> Tuple[pd.DataFrame, dict]:
    path = source_probability_path(out_dir, key)
    if not path.exists():
        raise FileNotFoundError(
            f"Probability file not found for {key}: {path}\n"
            f"Train this model or put a probabilities.csv file at this location."
        )
    df = pd.read_csv(path)
    id_col = get_id_col(df, path)
    proba_col = choose_col(df, PROBA_TEST_PRIORITY, "proba test", path)
    threshold = infer_threshold(path, df)

    out = pd.DataFrame({
        "ID_original": df[id_col],
        "ID_key": df[id_col].astype(str),
        key: pd.to_numeric(df[proba_col], errors="raise").astype(float),
    })
    if out["ID_key"].duplicated().any():
        raise ValueError(f"Duplicate IDs in {path}")

    info = {
        "key": key,
        "run_id": MODEL_REGISTRY[key]["run_id"],
        "probabilities_path": str(path),
        "proba_col": proba_col,
        "threshold": float(threshold),
        "n_test": int(len(out)),
        "mean": float(out[key].mean()),
        "min": float(out[key].min()),
        "max": float(out[key].max()),
    }
    return out, info


def load_oof_source(prob_path_str: str, key: str) -> Tuple[Optional[pd.DataFrame], dict]:
    prob_path = Path(prob_path_str)
    oof_path = find_oof_path(prob_path)
    if oof_path is None:
        return None, {"key": key, "oof_available": False, "reason": "not_found"}

    try:
        df = pd.read_csv(oof_path)
        y_col = get_y_col(df)
        if y_col is None:
            return None, {"key": key, "oof_available": False, "oof_path": str(oof_path), "reason": "no_y_col"}

        proba_col = choose_col(df, PROBA_OOF_PRIORITY, "proba OOF", oof_path)

        # User-level calibration when possible, consistent with the final smoothed probabilities.
        if "user_key" in df.columns:
            tmp = pd.DataFrame({
                "row_key": df["user_key"].astype(str),
                "y_true": df[y_col].astype(float),
                key: pd.to_numeric(df[proba_col], errors="raise").astype(float),
            })
            out = tmp.groupby("row_key", sort=False).agg({"y_true": "mean", key: "mean"}).reset_index()
            out["y_true"] = (out["y_true"] >= 0.5).astype(int)
            level = "user_key"
        else:
            row_key = df["index"].astype(str) if "index" in df.columns else pd.Series(np.arange(len(df))).astype(str)
            out = pd.DataFrame({
                "row_key": row_key,
                "y_true": df[y_col].astype(int),
                key: pd.to_numeric(df[proba_col], errors="raise").astype(float),
            })
            level = "row"

        if out["row_key"].duplicated().any():
            return None, {"key": key, "oof_available": False, "oof_path": str(oof_path), "reason": "duplicate_row_key"}

        return out, {
            "key": key,
            "oof_available": True,
            "oof_path": str(oof_path),
            "oof_level": level,
            "oof_y_col": y_col,
            "oof_proba_col": proba_col,
            "n_oof": int(len(out)),
            "mean": float(out[key].mean()),
        }
    except Exception as exc:
        return None, {"key": key, "oof_available": False, "oof_path": str(oof_path), "reason": repr(exc)}


def best_threshold(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    grid = np.unique(np.concatenate([
        np.linspace(0.30, 0.70, 801),
        np.quantile(p, np.linspace(0.001, 0.999, 400)),
    ]))
    best_t = 0.5
    best_acc = float(((p > 0.5).astype(int) == y).mean())
    for t in grid:
        acc = float(((p > t).astype(int) == y).mean())
        if acc > best_acc:
            best_t = float(t)
            best_acc = acc
    return best_t, best_acc


def create_final_submission(
    *,
    out_dir: str | Path = "outputs_final",
    blend_dir: str | Path | None = None,
    weights: Dict[str, float] | None = None,
    clean: bool = True,
) -> Path:
    """Create the final submission and return the submission.csv path."""
    out_dir = Path(out_dir).resolve()
    blend_dir = Path(blend_dir).resolve() if blend_dir is not None else out_dir / "final_blend"
    run_dir = blend_dir / "runs" / RUN_NAME
    weights = dict(weights or FINAL_WEIGHTS)
    s = float(sum(weights.values()))
    weights = {k: float(v) / s for k, v in weights.items()}

    if clean and run_dir.exists():
        shutil.rmtree(run_dir)
    ensure_dir(run_dir)
    ensure_dir(blend_dir / "inputs")

    print("=" * 100)
    print(f"[blend] {RUN_NAME}")
    print(f"[blend] source out_dir = {out_dir}")
    print(f"[blend] blend_dir      = {blend_dir}")
    print(f"[blend] weights        = {weights}")
    print("=" * 100)

    test_sources = {}
    source_infos = {}
    oof_sources = {}
    oof_infos = {}

    for key in weights:
        test_df, info = load_test_source(out_dir, key)
        test_sources[key] = test_df
        source_infos[key] = info
        oof_df, oof_info = load_oof_source(info["probabilities_path"], key)
        oof_sources[key] = oof_df
        oof_infos[key] = oof_info

        src_path = Path(info["probabilities_path"])
        shutil.copy2(src_path, blend_dir / "inputs" / f"{key}__{MODEL_REGISTRY[key]['run_id']}__probabilities.csv")
        if oof_info.get("oof_available"):
            shutil.copy2(Path(oof_info["oof_path"]), blend_dir / "inputs" / f"{key}__{MODEL_REGISTRY[key]['run_id']}__oof_predictions.csv")

        print(f"[source] {key:4s} {MODEL_REGISTRY[key]['run_id']}")
        print(f"         path={info['probabilities_path']}")
        print(f"         proba_col={info['proba_col']} threshold={info['threshold']:.6f} mean={info['mean']:.6f}")
        if oof_info.get("oof_available"):
            print(f"         oof={oof_info['oof_path']} col={oof_info['oof_proba_col']} level={oof_info['oof_level']}")
        else:
            print(f"         oof=unavailable ({oof_info.get('reason')})")

    # Test ID alignment.
    first = next(iter(weights))
    ref_ids = set(test_sources[first]["ID_key"])
    for key in weights:
        ids = set(test_sources[key]["ID_key"])
        if ids != ref_ids:
            raise ValueError(f"Test IDs not aligned for {key}: missing={len(ref_ids - ids)}, extra={len(ids - ref_ids)}")

    test = test_sources[first][["ID_original", "ID_key", first]].copy()
    for key in weights:
        if key == first:
            continue
        test = test.merge(test_sources[key][["ID_key", key]], on="ID_key", how="left", validate="one_to_one")
        if test[key].isna().any():
            raise ValueError(f"Missing test probabilities for {key}")

    p_test = np.zeros(len(test), dtype=float)
    for key, w in weights.items():
        p_test += w * test[key].to_numpy(float)

    threshold = float(sum(weights[k] * source_infos[k]["threshold"] for k in weights))
    threshold_method = "weighted_source_threshold"
    oof_acc = None
    oof_acc_05 = None
    n_oof = None

    if all(oof_sources.get(k) is not None for k in weights):
        base = oof_sources[first][["row_key", "y_true", first]].copy()
        ok = True
        for key in weights:
            if key == first:
                continue
            tmp = oof_sources[key][["row_key", "y_true", key]].copy()
            base = base.merge(tmp, on="row_key", how="inner", suffixes=("", f"__{key}"))
            yc = f"y_true__{key}"
            if yc in base.columns:
                if not (base["y_true"] == base[yc]).all():
                    ok = False
                    break
                base = base.drop(columns=[yc])
        if ok and len(base) > 0:
            p_oof = np.zeros(len(base), dtype=float)
            for key, w in weights.items():
                p_oof += w * base[key].to_numpy(float)
            threshold, oof_acc = best_threshold(base["y_true"].to_numpy(int), p_oof)
            oof_acc_05 = float(((p_oof > 0.5).astype(int) == base["y_true"].to_numpy(int)).mean())
            n_oof = int(len(base))
            threshold_method = "oof_user_calibrated_blend"

    pred = (p_test > threshold).astype(int)

    prob_df = pd.DataFrame({
        "ID": test["ID_original"],
        "proba_blend": p_test,
        "threshold": threshold,
        "Prediction": pred,
    })
    for key, w in weights.items():
        prob_df[f"src__{key}"] = test[key].to_numpy(float)
        prob_df[f"weight__{key}"] = w

    prob_path = run_dir / "probabilities.csv"
    sub_path = run_dir / "submission.csv"
    prob_df.to_csv(prob_path, index=False)
    prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)

    cfg = {
        "run_name": RUN_NAME,
        "weights": weights,
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "oof_acc": oof_acc,
        "oof_acc_05": oof_acc_05,
        "n_oof": n_oof,
        "test_positive_rate": float(pred.mean()),
        "test_proba_mean": float(p_test.mean()),
        "test_proba_min": float(p_test.min()),
        "test_proba_max": float(p_test.max()),
        "sources": source_infos,
        "oof_sources": oof_infos,
    }
    write_json(run_dir / "blend_config.json", cfg)

    plan = pd.DataFrame([{
        "run_name": RUN_NAME,
        "run_dir": str(run_dir),
        "submission": str(sub_path),
        "weights": json.dumps(weights),
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "oof_acc": oof_acc,
        "oof_acc_05": oof_acc_05,
        "n_oof": n_oof,
        "test_positive_rate": float(pred.mean()),
        "test_proba_mean": float(p_test.mean()),
    }])
    plan.to_csv(blend_dir / "submission_plan.csv", index=False)

    print("\n" + "=" * 100)
    print(f"[blend] created {sub_path}")
    print(f"[blend] threshold={threshold:.6f} ({threshold_method})")
    print(f"[blend] positive_rate={pred.mean():.6f}")
    if oof_acc is not None:
        print(f"[blend] oof_acc={oof_acc:.6f} / oof@0.5={oof_acc_05:.6f} / n_oof={n_oof}")
    print("=" * 100)
    return sub_path


if __name__ == "__main__":
    create_final_submission()
