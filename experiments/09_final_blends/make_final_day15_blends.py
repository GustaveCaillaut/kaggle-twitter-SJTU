#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_final_day15_blends.py

À mettre à la racine du projet.

But :
  - récupérer les nouveaux Transformers user-level + les runs campagne_laurent utiles ;
  - copier toutes les probas sources dans final_day15/inputs/ ;
  - construire 15 submissions finales dans final_day15/runs/<run_name>/submission.csv ;
  - calibrer les seuils sur OOF user-level quand possible ;
  - écrire final_day15/submission_plan.csv.

Ce script ne submit rien.

Lancement :
  python make_final_day15_blends.py --clean
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
# Sources utilisées
# ============================================================

SOURCE_SPECS = {
    # Nouveau meilleur socle : CamemBERT user-level v2_no_source.
    "CAMU": {
        "label": "CAM_USER_Y11BAL_l256",
        "paths": [
            "user_transformer_campaign_v1/runs/CAM_USER_Y11BAL_l256/probabilities.csv",
            "laurent_user_pipeline_csv_v1/res_transormers/CAM_USER_Y11BAL_l256/probabilities.csv",
            "laurent_user_pipeline_csv_v1/res_transformers/CAM_USER_Y11BAL_l256/probabilities.csv",
        ],
        "run_names": ["CAM_USER_Y11BAL_l256"],
    },

    # Nouveaux Twitter-XLM-R user-level.
    "TX11": {
        "label": "TXLMR_USER_Y11BAL_l256",
        "paths": [
            "user_transformer_campaign_v1/runs/TXLMR_USER_Y11BAL_l256/probabilities.csv",
        ],
        "run_names": ["TXLMR_USER_Y11BAL_l256"],
    },
    "TX26": {
        "label": "TXLMR_USER_Y26_l256",
        "paths": [
            "user_transformer_campaign_v1/runs/TXLMR_USER_Y26_l256/probabilities.csv",
        ],
        "run_names": ["TXLMR_USER_Y26_l256"],
    },

    # CamemBERT tweet-only : pas soumis seul par défaut, mais utilisable si tu ajoutes des blends.
    "CAMT": {
        "label": "CAM_USER_TWEETONLY_l256",
        "paths": [
            "user_transformer_campaign_v1/runs/CAM_USER_TWEETONLY_l256/probabilities.csv",
        ],
        "run_names": ["CAM_USER_TWEETONLY_l256"],
    },

    # Campagne Laurent non-transformer.
    "C12": {
        "label": "C12_catboost_stack_text",
        "paths": ["campagne_laurent/downloaded_runs/C12_catboost_stack_text/probabilities.csv"],
        "run_names": ["C12_catboost_stack_text"],
    },
    "C09": {
        "label": "C09_lgbm_svd200",
        "paths": ["campagne_laurent/downloaded_runs/C09_lgbm_svd200/probabilities.csv"],
        "run_names": ["C09_lgbm_svd200"],
    },
    "C15": {
        "label": "C15_mlp_svd100",
        "paths": ["campagne_laurent/downloaded_runs/C15_mlp_svd100/probabilities.csv"],
        "run_names": ["C15_mlp_svd100"],
    },
    "C06": {
        "label": "C06_lgbm_stack_text",
        "paths": ["campagne_laurent/downloaded_runs/C06_lgbm_stack_text/probabilities.csv"],
        "run_names": ["C06_lgbm_stack_text"],
    },
    "C07": {
        "label": "C07_lgbm_stack_text_p5",
        "paths": ["campagne_laurent/downloaded_runs/C07_lgbm_stack_text_p5/probabilities.csv"],
        "run_names": ["C07_lgbm_stack_text_p5"],
    },
}


# ============================================================
# 15 submits proposés pour le dernier jour
# ============================================================

SUBMISSION_PLAN = [
    # D'abord les deux nouveaux TXLM-R individuels : infos publiques utiles.
    ("01_ind_TX11", {"TX11": 1.00}),
    ("02_ind_TX26", {"TX26": 1.00}),

    # Remplacer C12 par C09 dans le meilleur blend public, vu que C09 seul a mieux généralisé.
    ("03_CAMU70_C09_20_C15_10", {"CAMU": 0.70, "C09": 0.20, "C15": 0.10}),
    ("04_CAMU75_C09_15_C15_10", {"CAMU": 0.75, "C09": 0.15, "C15": 0.10}),
    ("05_CAMU80_C09_10_C15_10", {"CAMU": 0.80, "C09": 0.10, "C15": 0.10}),

    # Mélanges robustes CAMU + C09 + C12 + C15.
    ("06_CAMU65_C09_20_C12_10_C15_05", {"CAMU": 0.65, "C09": 0.20, "C12": 0.10, "C15": 0.05}),
    ("07_CAMU70_C09_15_C12_10_C15_05", {"CAMU": 0.70, "C09": 0.15, "C12": 0.10, "C15": 0.05}),
    ("08_CAMU60_C09_25_C12_10_C15_05", {"CAMU": 0.60, "C09": 0.25, "C12": 0.10, "C15": 0.05}),
    ("09_CAMU70_C12_15_C09_10_C15_05", {"CAMU": 0.70, "C12": 0.15, "C09": 0.10, "C15": 0.05}),

    # Variantes proches du 0.865 mais pas micro-tunées.
    ("10_CAMU75_C12_15_C15_10", {"CAMU": 0.75, "C12": 0.15, "C15": 0.10}),
    ("11_CAMU80_C12_10_C15_10", {"CAMU": 0.80, "C12": 0.10, "C15": 0.10}),

    # Ajouter un peu de TX11 : diversité Transformer sans trop dégrader le socle CAMU.
    ("12_CAMU65_C12_20_C15_10_TX11_05", {"CAMU": 0.65, "C12": 0.20, "C15": 0.10, "TX11": 0.05}),
    ("13_CAMU70_C09_15_TX11_10_C15_05", {"CAMU": 0.70, "C09": 0.15, "TX11": 0.10, "C15": 0.05}),
    ("14_CAMU60_C09_20_C12_10_C15_05_TX11_05", {"CAMU": 0.60, "C09": 0.20, "C12": 0.10, "C15": 0.05, "TX11": 0.05}),

    # Une variante avec TX26, dont la calibration/test positive rate est différente de TX11.
    ("15_CAMU65_C09_15_C12_10_C15_05_TX26_05", {"CAMU": 0.65, "C09": 0.15, "C12": 0.10, "C15": 0.05, "TX26": 0.05}),
]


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


# ============================================================
# Helpers
# ============================================================

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in str(s))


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


def find_threshold_in_json(obj) -> Optional[float]:
    if isinstance(obj, dict):
        for k in ["threshold", "calibrated_threshold", "deploy_threshold", "threshold_smooth", "best_threshold"]:
            if k in obj:
                try:
                    return float(obj[k])
                except Exception:
                    pass
        for v in obj.values():
            r = find_threshold_in_json(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_threshold_in_json(v)
            if r is not None:
                return r
    return None


def choose_col(df: pd.DataFrame, priority: List[str], role: str, path: Path) -> str:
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
        f"Impossible de trouver une colonne {role} dans {path}\n"
        f"Colonnes={list(df.columns)}\n"
        f"Numériques candidates={numeric}"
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


def scan_probability_files(root: Path, out_dir: Path) -> List[Path]:
    skip = {".git", "__pycache__", ".ipynb_checkpoints"}
    out = []
    for p in root.rglob("probabilities.csv"):
        if out_dir in p.resolve().parents:
            continue
        if any(part in skip for part in p.parts):
            continue
        out.append(p)
    return sorted(out, key=lambda x: str(x))


def find_prob_path(root: Path, out_dir: Path, spec: dict) -> Path:
    for rel in spec.get("paths", []):
        p = root / rel
        if p.exists():
            return p

    all_probs = scan_probability_files(root, out_dir)

    for rn in spec.get("run_names", []):
        hits = [p for p in all_probs if p.parent.name == rn]
        if hits:
            return sorted(hits, key=lambda x: len(str(x)))[0]

    for rn in spec.get("run_names", []):
        hits = [p for p in all_probs if rn in str(p)]
        if hits:
            return sorted(hits, key=lambda x: len(str(x)))[0]

    raise FileNotFoundError(f"Impossible de trouver probabilities.csv pour {spec}")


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


def load_test_source(root: Path, out_dir: Path, key: str, spec: dict) -> Tuple[pd.DataFrame, dict]:
    path = find_prob_path(root, out_dir, spec)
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
        "label": spec.get("label", key),
        "probabilities_path": str(path),
        "id_col": id_col,
        "proba_col": proba_col,
        "threshold": float(threshold),
        "n_test": int(len(out)),
        "proba_mean": float(out[key].mean()),
        "proba_min": float(out[key].min()),
        "proba_max": float(out[key].max()),
    }
    return out, info


def load_oof_source(key: str, prob_path_str: str) -> Tuple[Optional[pd.DataFrame], dict]:
    prob_path = Path(prob_path_str)
    oof_path = find_oof_path(prob_path)
    info = {"key": key, "oof_available": False, "oof_path": None}
    if oof_path is None:
        return None, {**info, "reason": "not_found"}

    try:
        df = pd.read_csv(oof_path)
        y_col = get_y_col(df)
        if y_col is None:
            return None, {**info, "oof_path": str(oof_path), "reason": "no_y_col"}

        proba_col = choose_col(df, PROBA_OOF_PRIORITY, "proba OOF", oof_path)

        # On ramène tout au niveau user_key si possible, car les probas test sont déjà user-smoothed.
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
            return None, {**info, "oof_path": str(oof_path), "reason": "duplicate_row_key"}

        return out, {
            **info,
            "oof_available": True,
            "oof_path": str(oof_path),
            "oof_level": level,
            "oof_y_col": y_col,
            "oof_proba_col": proba_col,
            "n_oof": int(len(out)),
            "oof_mean": float(out[key].mean()),
        }
    except Exception as e:
        return None, {**info, "oof_path": str(oof_path), "reason": repr(e)}


def best_threshold(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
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
            best_acc = acc
            best_t = float(t)
    return best_t, best_acc


def build_one_submission(
    name: str,
    weights: Dict[str, float],
    test_sources: Dict[str, pd.DataFrame],
    source_infos: Dict[str, dict],
    oof_sources: Dict[str, Optional[pd.DataFrame]],
    out_dir: Path,
    order: int,
) -> dict:
    total = sum(weights.values())
    weights = {k: float(v) / total for k, v in weights.items()}

    first = next(iter(weights))
    test = test_sources[first][["ID_original", "ID_key", first]].copy()

    for k in weights:
        if k == first:
            continue
        test = test.merge(
            test_sources[k][["ID_key", k]],
            on="ID_key",
            how="left",
            validate="one_to_one",
        )
        if test[k].isna().any():
            raise ValueError(f"{name}: proba manquante pour {k}")

    p_test = np.zeros(len(test), dtype=float)
    for k, w in weights.items():
        p_test += w * test[k].to_numpy(float)

    threshold = float(sum(weights[k] * source_infos[k]["threshold"] for k in weights))
    threshold_method = "weighted_source_threshold"
    oof_acc = None
    oof_acc_05 = None
    n_oof = None

    if all(oof_sources.get(k) is not None for k in weights):
        base = oof_sources[first][["row_key", "y_true", first]].copy()
        ok = True
        for k in weights:
            if k == first:
                continue
            tmp = oof_sources[k][["row_key", "y_true", k]].copy()
            base = base.merge(tmp, on="row_key", how="inner", suffixes=("", f"__{k}"))
            yc = f"y_true__{k}"
            if yc in base.columns:
                if not (base["y_true"] == base[yc]).all():
                    ok = False
                    break
                base = base.drop(columns=[yc])
        if ok and len(base) > 0:
            p_oof = np.zeros(len(base), dtype=float)
            for k, w in weights.items():
                p_oof += w * base[k].to_numpy(float)
            threshold, oof_acc = best_threshold(base["y_true"].to_numpy(int), p_oof)
            oof_acc_05 = float(((p_oof > 0.5).astype(int) == base["y_true"].to_numpy(int)).mean())
            n_oof = int(len(base))
            threshold_method = "oof_user_calibrated_blend"

    pred = (p_test > threshold).astype(int)

    run_dir = ensure_dir(out_dir / "runs" / name)
    prob_df = pd.DataFrame({
        "ID": test["ID_original"],
        "proba_blend": p_test,
        "threshold": threshold,
        "Prediction": pred,
    })
    for k in weights:
        prob_df[f"src__{k}"] = test[k].to_numpy(float)
        prob_df[f"weight__{k}"] = weights[k]

    prob_df.to_csv(run_dir / "probabilities.csv", index=False)
    prob_df[["ID", "Prediction"]].to_csv(run_dir / "submission.csv", index=False)

    cfg = {
        "order": order,
        "run_name": name,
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
        "sources": {k: source_infos[k] for k in weights},
    }
    write_json(run_dir / "blend_config.json", cfg)

    return {
        "order": order,
        "run_name": name,
        "run_dir": str(run_dir),
        "submission": str(run_dir / "submission.csv"),
        "weights": json.dumps(weights, ensure_ascii=False),
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "oof_acc": oof_acc,
        "oof_acc_05": oof_acc_05,
        "n_oof": n_oof,
        "test_positive_rate": float(pred.mean()),
        "test_proba_mean": float(p_test.mean()),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=".")
    p.add_argument("--out-dir", type=str, default="final_day15")
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    out_dir = (root / args.out_dir).resolve()

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "inputs")

    needed = sorted({k for _, w in SUBMISSION_PLAN for k in w})

    print("=" * 100)
    print("[make_final_day15_blends]")
    print(f"root    = {root}")
    print(f"out_dir = {out_dir}")
    print(f"needed  = {needed}")
    print("=" * 100)

    test_sources = {}
    source_infos = {}
    oof_sources = {}
    oof_infos = {}

    for k in needed:
        spec = SOURCE_SPECS[k]
        print(f"\n[source] {k} ({spec.get('label')})")
        test_df, info = load_test_source(root, out_dir, k, spec)
        test_sources[k] = test_df
        source_infos[k] = info

        prob_path = Path(info["probabilities_path"])
        dst = out_dir / "inputs" / f"{k}__{safe_name(info['label'])}__probabilities.csv"
        shutil.copy2(prob_path, dst)
        info["copied_probabilities_to"] = str(dst)

        oof_df, oi = load_oof_source(k, info["probabilities_path"])
        oof_sources[k] = oof_df
        oof_infos[k] = oi
        if oi.get("oof_available"):
            dst_oof = out_dir / "inputs" / f"{k}__{safe_name(info['label'])}__oof_predictions.csv"
            shutil.copy2(Path(oi["oof_path"]), dst_oof)
            oi["copied_oof_to"] = str(dst_oof)

        print(f"  probas     : {info['probabilities_path']}")
        print(f"  proba_col  : {info['proba_col']}")
        print(f"  threshold  : {info['threshold']:.6f}")
        print(f"  test mean  : {info['proba_mean']:.6f}")
        if oi.get("oof_available"):
            print(f"  oof        : {oi['oof_path']} / {oi['oof_proba_col']} / level={oi['oof_level']} / n={oi['n_oof']}")
        else:
            print(f"  oof        : unavailable ({oi.get('reason')})")

    # Vérif alignement test.
    ref = needed[0]
    ref_ids = set(test_sources[ref]["ID_key"])
    for k in needed:
        ids = set(test_sources[k]["ID_key"])
        if ids != ref_ids:
            raise ValueError(f"IDs test non alignés pour {k}: missing={len(ref_ids - ids)}, extra={len(ids - ref_ids)}")

    write_json(out_dir / "source_manifest.json", {"sources": source_infos, "oof": oof_infos})

    rows = []
    for i, (name, weights) in enumerate(SUBMISSION_PLAN, start=1):
        print(f"\n[make] {i:02d} {name}: {weights}")
        row = build_one_submission(
            name=name,
            weights=weights,
            test_sources=test_sources,
            source_infos=source_infos,
            oof_sources=oof_sources,
            out_dir=out_dir,
            order=i,
        )
        rows.append(row)
        print(f"  threshold={row['threshold']:.6f} ({row['threshold_method']})")
        print(f"  pos_rate ={row['test_positive_rate']:.6f}")
        if row["oof_acc"] is not None:
            print(f"  oof_acc  ={row['oof_acc']:.6f} / oof@0.5={row['oof_acc_05']:.6f}")

    plan = pd.DataFrame(rows)
    plan.to_csv(out_dir / "submission_plan.csv", index=False)

    print("\n" + "=" * 100)
    print(f"Done: {out_dir / 'submission_plan.csv'}")
    for r in rows:
        print(f"{int(r['order']):02d}. {r['run_name']} -> {r['submission']}")
    print("=" * 100)


if __name__ == "__main__":
    main()
