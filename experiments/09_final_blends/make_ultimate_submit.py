#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_ultimate_submit.py

Dernier submit : moyenne des trois blends publics à 0.866.

Les trois meilleurs connus étaient :
  12 = CAMU65 C12_20 C15_10 TX11_05
  16 = CAMU60 C12_20 C15_10 TX11_10
  20 = CAMU60 C12_20 C15_10 TX11_05 TX26_05

Moyenne des poids :
  CAMU = 61.6667%
  C12  = 20.0000%
  C15  = 10.0000%
  TX11 =  6.6667%
  TX26 =  1.6667%

Lancement :
  python make_ultimate_submit.py

Sortie :
  ultimate_submit/runs/23_AVG_TOP3_866/submission.csv
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


RUN_NAME = "23_AVG_TOP3_866"
OUT_DIR = Path("ultimate_submit")
RUN_DIR = OUT_DIR / "runs" / RUN_NAME

SOURCES = {
    "CAMU": {
        "path": Path("user_transformer_campaign_v1/runs/CAM_USER_Y11BAL_l256/probabilities.csv"),
        "label": "CAM_USER_Y11BAL_l256",
    },
    "C12": {
        "path": Path("campagne_laurent/downloaded_runs/C12_catboost_stack_text/probabilities.csv"),
        "label": "C12_catboost_stack_text",
    },
    "C15": {
        "path": Path("campagne_laurent/downloaded_runs/C15_mlp_svd100/probabilities.csv"),
        "label": "C15_mlp_svd100",
    },
    "TX11": {
        "path": Path("user_transformer_campaign_v1/runs/TXLMR_USER_Y11BAL_l256/probabilities.csv"),
        "label": "TXLMR_USER_Y11BAL_l256",
    },
    "TX26": {
        "path": Path("user_transformer_campaign_v1/runs/TXLMR_USER_Y26_l256/probabilities.csv"),
        "label": "TXLMR_USER_Y26_l256",
    },
}

WEIGHTS = {
    "CAMU": 0.6166666667,
    "C12":  0.2000000000,
    "C15":  0.1000000000,
    "TX11": 0.0666666667,
    "TX26": 0.0166666667,
}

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

Y_COLS = ["y_true", "target", "label", "Label", "y", "Y"]


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_json(path: Path, obj) -> None:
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
        f"Impossible de trouver la colonne {role} dans {path}\n"
        f"Colonnes={list(df.columns)}\n"
        f"Numériques candidates={numeric}"
    )


def get_id_col(df: pd.DataFrame, path: Path) -> str:
    for c in ["ID", "challenge_id", "id"]:
        if c in df.columns:
            return c
    raise ValueError(f"Aucune colonne ID/challenge_id dans {path}")


def get_y_col(df: pd.DataFrame) -> Optional[str]:
    for c in Y_COLS:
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
        return float(df["threshold"].dropna().iloc[0])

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


def load_test_source(key: str, spec: dict):
    path = spec["path"]
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable pour {key}: {path}")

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
        raise ValueError(f"IDs dupliqués dans {path}")

    info = {
        "key": key,
        "label": spec["label"],
        "probabilities_path": str(path),
        "proba_col": proba_col,
        "threshold": float(threshold),
        "n_test": int(len(out)),
        "mean": float(out[key].mean()),
        "min": float(out[key].min()),
        "max": float(out[key].max()),
    }
    return out, info


def load_oof_source(key: str, spec: dict):
    prob_path = spec["path"]
    oof_path = find_oof_path(prob_path)
    if oof_path is None:
        return None, {"key": key, "oof_available": False, "reason": "not_found"}

    try:
        df = pd.read_csv(oof_path)
        y_col = get_y_col(df)
        if y_col is None:
            return None, {"key": key, "oof_available": False, "oof_path": str(oof_path), "reason": "no_y_col"}

        proba_col = choose_col(df, PROBA_OOF_PRIORITY, "proba OOF", oof_path)

        # Calibration au niveau user_key quand possible, cohérent avec le smoothing final.
        if "user_key" in df.columns:
            tmp = pd.DataFrame({
                "row_key": df["user_key"].astype(str),
                "y_true": df[y_col].astype(float),
                key: pd.to_numeric(df[proba_col], errors="raise").astype(float),
            })
            out = tmp.groupby("row_key", sort=False).agg({
                "y_true": "mean",
                key: "mean",
            }).reset_index()
            out["y_true"] = (out["y_true"] >= 0.5).astype(int)
            level = "user_key"
        else:
            if "index" in df.columns:
                row_key = df["index"].astype(str)
            else:
                row_key = pd.Series(np.arange(len(df)).astype(str))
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
    except Exception as e:
        return None, {"key": key, "oof_available": False, "oof_path": str(oof_path), "reason": repr(e)}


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


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    ensure_dir(RUN_DIR)
    ensure_dir(OUT_DIR / "inputs")

    print("=" * 100)
    print("[ultimate submit] AVG_TOP3_866")
    print("weights:", WEIGHTS)
    print("=" * 100)

    test_sources = {}
    source_infos = {}
    oof_sources = {}
    oof_infos = {}

    for key, spec in SOURCES.items():
        print(f"\n[source] {key}: {spec['label']}")
        test_df, info = load_test_source(key, spec)
        oof_df, oof_info = load_oof_source(key, spec)

        test_sources[key] = test_df
        source_infos[key] = info
        oof_sources[key] = oof_df
        oof_infos[key] = oof_info

        shutil.copy2(spec["path"], OUT_DIR / "inputs" / f"{key}__{spec['label']}__probabilities.csv")
        if oof_info.get("oof_available"):
            shutil.copy2(Path(oof_info["oof_path"]), OUT_DIR / "inputs" / f"{key}__{spec['label']}__oof_predictions.csv")

        print(f"  path      : {info['probabilities_path']}")
        print(f"  proba_col : {info['proba_col']}")
        print(f"  threshold : {info['threshold']:.6f}")
        print(f"  mean      : {info['mean']:.6f}")
        if oof_info.get("oof_available"):
            print(f"  oof       : {oof_info['oof_path']} / {oof_info['oof_proba_col']} / level={oof_info['oof_level']}")
        else:
            print(f"  oof       : unavailable ({oof_info.get('reason')})")

    # Vérifie alignement des IDs.
    ref_key = next(iter(WEIGHTS))
    ref_ids = set(test_sources[ref_key]["ID_key"])
    for key in WEIGHTS:
        ids = set(test_sources[key]["ID_key"])
        if ids != ref_ids:
            raise ValueError(f"IDs non alignés pour {key}: missing={len(ref_ids - ids)}, extra={len(ids - ref_ids)}")

    # Blend test.
    first = next(iter(WEIGHTS))
    test = test_sources[first][["ID_original", "ID_key", first]].copy()
    for key in WEIGHTS:
        if key == first:
            continue
        test = test.merge(test_sources[key][["ID_key", key]], on="ID_key", how="left", validate="one_to_one")
        if test[key].isna().any():
            raise ValueError(f"Probas test manquantes pour {key}")

    p_test = np.zeros(len(test), dtype=float)
    for key, w in WEIGHTS.items():
        p_test += w * test[key].to_numpy(float)

    # Threshold par OOF si possible, sinon moyenne pondérée des seuils source.
    threshold = float(sum(WEIGHTS[k] * source_infos[k]["threshold"] for k in WEIGHTS))
    threshold_method = "weighted_source_threshold"
    oof_acc = None
    oof_acc_05 = None
    n_oof = None

    if all(oof_sources.get(k) is not None for k in WEIGHTS):
        base = oof_sources[first][["row_key", "y_true", first]].copy()
        ok = True
        for key in WEIGHTS:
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
            for key, w in WEIGHTS.items():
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
    for key, w in WEIGHTS.items():
        prob_df[f"src__{key}"] = test[key].to_numpy(float)
        prob_df[f"weight__{key}"] = w

    prob_df.to_csv(RUN_DIR / "probabilities.csv", index=False)
    prob_df[["ID", "Prediction"]].to_csv(RUN_DIR / "submission.csv", index=False)

    cfg = {
        "run_name": RUN_NAME,
        "weights": WEIGHTS,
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
    write_json(RUN_DIR / "blend_config.json", cfg)

    plan = pd.DataFrame([{
        "order": 23,
        "run_name": RUN_NAME,
        "run_dir": str(RUN_DIR),
        "submission": str(RUN_DIR / "submission.csv"),
        "weights": json.dumps(WEIGHTS),
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "oof_acc": oof_acc,
        "oof_acc_05": oof_acc_05,
        "n_oof": n_oof,
        "test_positive_rate": float(pred.mean()),
        "test_proba_mean": float(p_test.mean()),
    }])
    plan.to_csv(OUT_DIR / "submission_plan.csv", index=False)

    print("\n" + "=" * 100)
    print(f"Created: {RUN_DIR / 'submission.csv'}")
    print(f"threshold={threshold:.6f} ({threshold_method})")
    print(f"positive_rate={pred.mean():.6f}")
    if oof_acc is not None:
        print(f"oof_acc={oof_acc:.6f} / oof@0.5={oof_acc_05:.6f} / n_oof={n_oof}")
    print("=" * 100)


if __name__ == "__main__":
    main()
