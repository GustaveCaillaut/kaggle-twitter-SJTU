#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_final_evening15_blends.py

À mettre à la racine du projet.

But :
  - récupérer les probas utiles déjà présentes dans le projet ;
  - copier les fichiers sources dans final_evening15/inputs/ ;
  - construire 15 soumissions candidates dans final_evening15/runs/<run_name>/submission.csv ;
  - calibrer les seuils sur les OOF si les OOF sont disponibles et alignables ;
  - écrire final_evening15/submission_plan.csv pour le script PowerShell.

Important :
  - ce script NE SUBMIT RIEN ;
  - le submit est fait ensuite par submit_final_evening15.ps1.

Lancement :
  python make_final_evening15_blends.py

Optionnel :
  python make_final_evening15_blends.py --root . --out-dir final_evening15 --clean
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ============================================================
# Sources
# ============================================================

SOURCE_SPECS = {
    # Meilleur modèle actuel : Laurent calibré, déjà soumis.
    "L": {
        "label": "laurent_calibrated",
        "fixed_paths": [
            "laurent_user_pipeline_csv_v1/res_code_laurent_v1/probabilities.csv",
        ],
        "run_names": ["res_code_laurent_v1"],
        "threshold_jsons": [
            "laurent_user_pipeline_csv_v1/res_code_laurent_v1/bundle.json",
            "laurent_user_pipeline_csv_v1/res_code_laurent_v1/cv_results.json",
        ],
        "oof_candidates": [
            "laurent_user_pipeline_csv_v1/res_code_laurent_v1/oof_predictions.csv",
            "laurent_user_pipeline_csv_v1/res_code_laurent_v1/oof_user_predictions.csv",
        ],
    },

    # Nouveau Transformer user-level : premier run CAM_USER_Y11BAL_l256.
    # Peut être extrait d'un zip si tu n'as pas dézippé result1.zip.
    "CAMU": {
        "label": "camembert_user_level",
        "fixed_paths": [
            "user_transformer_campaign_v1/runs/CAM_USER_Y11BAL_l256/probabilities.csv",
            "laurent_user_pipeline_csv_v1/res_transormers/CAM_USER_Y11BAL_l256/probabilities.csv",
            "laurent_user_pipeline_csv_v1/res_transformers/CAM_USER_Y11BAL_l256/probabilities.csv",
        ],
        "run_names": ["CAM_USER_Y11BAL_l256"],
        "zip_hints": [
            "laurent_user_pipeline_csv_v1/res_transormers/result1.zip",
            "laurent_user_pipeline_csv_v1/res_transformers/result1.zip",
        ],
    },

    # Campagne Laurent user-level sans Transformer.
    "C12": {
        "label": "C12_catboost_stack_text",
        "fixed_paths": ["campagne_laurent/downloaded_runs/C12_catboost_stack_text/probabilities.csv"],
        "run_names": ["C12_catboost_stack_text"],
    },
    "C11": {
        "label": "C11_catboost_reg",
        "fixed_paths": ["campagne_laurent/downloaded_runs/C11_catboost_reg/probabilities.csv"],
        "run_names": ["C11_catboost_reg"],
    },
    "C09": {
        "label": "C09_lgbm_svd200",
        "fixed_paths": ["campagne_laurent/downloaded_runs/C09_lgbm_svd200/probabilities.csv"],
        "run_names": ["C09_lgbm_svd200"],
    },
    "C07": {
        "label": "C07_lgbm_stack_text_p5",
        "fixed_paths": ["campagne_laurent/downloaded_runs/C07_lgbm_stack_text_p5/probabilities.csv"],
        "run_names": ["C07_lgbm_stack_text_p5"],
    },
    "C06": {
        "label": "C06_lgbm_stack_text",
        "fixed_paths": ["campagne_laurent/downloaded_runs/C06_lgbm_stack_text/probabilities.csv"],
        "run_names": ["C06_lgbm_stack_text"],
    },
    "C15": {
        "label": "C15_mlp_svd100",
        "fixed_paths": ["campagne_laurent/downloaded_runs/C15_mlp_svd100/probabilities.csv"],
        "run_names": ["C15_mlp_svd100"],
    },
}


# ============================================================
# Les 15 submissions du soir
# ============================================================

SUBMISSION_PLAN = [
    # Individuels importants.
    ("01_ind_CAMU", {"CAMU": 1.00}),
    ("02_ind_C12",  {"C12":  1.00}),
    ("03_ind_C11",  {"C11":  1.00}),
    ("04_ind_C09",  {"C09":  1.00}),
    ("05_ind_C07",  {"C07":  1.00}),
    ("06_ind_C06",  {"C06":  1.00}),

    # Blends Laurent + nouveau CamemBERT user-level.
    ("07_L90_CAMU10", {"L": 0.90, "CAMU": 0.10}),
    ("08_L85_CAMU15", {"L": 0.85, "CAMU": 0.15}),
    ("09_L80_CAMU20", {"L": 0.80, "CAMU": 0.20}),

    # Blends Laurent + meilleur modèle campagne Laurent non soumis.
    ("10_L85_C12_15", {"L": 0.85, "C12": 0.15}),
    ("11_L80_C12_20", {"L": 0.80, "C12": 0.20}),

    # Blends trois familles : Laurent + Transformer user-level + CatBoost user-level.
    ("12_L75_CAMU15_C12_10", {"L": 0.75, "CAMU": 0.15, "C12": 0.10}),
    ("13_L70_CAMU20_C12_10", {"L": 0.70, "CAMU": 0.20, "C12": 0.10}),

    # Blends sans Laurent : candidat nouveau socle et blend campagne.
    ("14_CAMU70_C12_20_C15_10", {"CAMU": 0.70, "C12": 0.20, "C15": 0.10}),
    ("15_C12_68_C06_20_C15_12", {"C12": 0.68, "C06": 0.20, "C15": 0.12}),
]


PROBA_COL_PRIORITY_TEST = [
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

PROBA_COL_PRIORITY_OOF = [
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

Y_COL_PRIORITY = ["y_true", "target", "label", "Label", "y", "Y", "Prediction_true"]


# ============================================================
# Utils
# ============================================================

def safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def write_json(path: Path, obj) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def choose_col(df: pd.DataFrame, priority: List[str], role: str, path: Path) -> str:
    for c in priority:
        if c in df.columns:
            return c

    numeric = [
        c for c in df.columns
        if c not in {"ID", "challenge_id", "Prediction", "index", "fold", "user_key"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if len(numeric) == 1:
        return numeric[0]

    raise ValueError(
        f"Impossible de trouver une colonne {role} dans {path}.\n"
        f"Colonnes={list(df.columns)}\n"
        f"Numériques candidates={numeric}"
    )


def get_id_col(df: pd.DataFrame, path: Path) -> str:
    for c in ["ID", "challenge_id", "id"]:
        if c in df.columns:
            return c
    raise ValueError(f"Aucune colonne ID/challenge_id dans {path}. Colonnes={list(df.columns)}")


def get_y_col(df: pd.DataFrame, path: Path) -> Optional[str]:
    for c in Y_COL_PRIORITY:
        if c in df.columns:
            return c
    return None


def maybe_threshold_from_df(df: pd.DataFrame) -> Optional[float]:
    if "threshold" in df.columns and df["threshold"].notna().any():
        try:
            return float(df["threshold"].dropna().iloc[0])
        except Exception:
            pass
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
            r = find_threshold_in_json(v)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_threshold_in_json(v)
            if r is not None:
                return r
    return None


def infer_source_threshold(root: Path, prob_path: Path, df: pd.DataFrame, spec: dict) -> float:
    # 1) colonne threshold dans probabilities.csv
    t = maybe_threshold_from_df(df)
    if t is not None:
        return t

    # 2) result.json dans le même dossier
    for name in ["result.json", "blend_config.json", "fusion_config.json", "bundle.json", "cv_results.json"]:
        obj = read_json(prob_path.parent / name)
        t = find_threshold_in_json(obj)
        if t is not None:
            return t

    # 3) jsons explicites du spec
    for jp in spec.get("threshold_jsons", []):
        obj = read_json(root / jp)
        t = find_threshold_in_json(obj)
        if t is not None:
            return t

    # 4) fallback
    return 0.5


def copy_file(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def scan_probabilities(root: Path) -> List[Path]:
    skip_parts = {".git", "__pycache__", ".ipynb_checkpoints", "final_evening15"}
    out = []
    for p in root.rglob("probabilities.csv"):
        if any(part in skip_parts for part in p.parts):
            continue
        out.append(p)
    return sorted(out, key=lambda x: str(x))


def find_file_by_run(root: Path, spec: dict) -> Optional[Path]:
    # chemins fixes
    for rel in spec.get("fixed_paths", []):
        p = root / rel
        if p.exists():
            return p

    # recherche récursive par nom de dossier/run
    all_probs = scan_probabilities(root)
    for rn in spec.get("run_names", []):
        exact = [p for p in all_probs if p.parent.name == rn]
        if exact:
            return sorted(exact, key=lambda x: len(str(x)))[0]
    for rn in spec.get("run_names", []):
        soft = [p for p in all_probs if rn in str(p)]
        if soft:
            return sorted(soft, key=lambda x: len(str(x)))[0]
    return None


def extract_from_zip_if_needed(root: Path, out_dir: Path, spec_key: str, spec: dict) -> Optional[Path]:
    """
    Si le fichier probabilities.csv n'existe que dans un zip, l'extrait dans out_dir/inputs/from_zip/<spec_key>/.
    """
    zip_candidates = []

    for rel in spec.get("zip_hints", []):
        p = root / rel
        if p.exists():
            zip_candidates.append(p)

    # fallback : tous les zips du projet, mais on évite les dossiers de sortie.
    for p in root.rglob("*.zip"):
        if out_dir in p.parents:
            continue
        if p not in zip_candidates:
            zip_candidates.append(p)

    run_names = spec.get("run_names", [])
    for zp in zip_candidates:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                prob_members = [m for m in names if m.endswith("probabilities.csv")]
                selected_member = None

                # Cas normal : le nom du run apparaît dans le chemin du zip.
                for rn in run_names:
                    hits = [m for m in prob_members if rn in m]
                    if hits:
                        selected_member = sorted(hits, key=len)[0]
                        break

                # Cas result1.zip : archive plate avec directement probabilities.csv,
                # oof_predictions.csv, result.json, etc., sans dossier CAM_USER_Y11BAL_l256.
                if selected_member is None and len(prob_members) == 1:
                    selected_member = prob_members[0]

                if selected_member is None:
                    continue

                member = selected_member
                extract_dir = ensure_dir(out_dir / "inputs" / "from_zip" / safe_name(spec_key))

                # extrait tous les fichiers utiles du même dossier zip
                prefix = str(Path(member).parent).replace("\\", "/")
                useful_suffixes = {
                    "probabilities.csv",
                    "oof_predictions.csv",
                    "result.json",
                    "config.json",
                    "submission.csv",
                    "submission_05.csv",
                    "feature_info.json",
                }

                for m in names:
                    same_dir = (prefix == "." and "/" not in m) or (prefix != "." and m.startswith(prefix + "/"))
                    if same_dir and Path(m).name in useful_suffixes:
                        zf.extract(m, extract_dir)

                extracted = extract_dir / member
                if extracted.exists():
                    return extracted
        except zipfile.BadZipFile:
            continue
        except Exception:
            continue
    return None


def find_oof_for_source(root: Path, prob_path: Path, out_dir: Path, spec_key: str, spec: dict) -> Optional[Path]:
    # explicites
    for rel in spec.get("oof_candidates", []):
        p = root / rel
        if p.exists():
            return p

    # même dossier
    for name in ["oof_predictions.csv", "oof_user_predictions.csv", "stack_oof_predictions.csv"]:
        p = prob_path.parent / name
        if p.exists():
            return p

    # si extrait de zip, même logique
    for p in prob_path.parent.rglob("oof_predictions.csv"):
        return p

    return None


def load_test_source(root: Path, out_dir: Path, key: str, spec: dict) -> Tuple[pd.DataFrame, dict]:
    prob_path = find_file_by_run(root, spec)
    if prob_path is None:
        prob_path = extract_from_zip_if_needed(root, out_dir, key, spec)
    if prob_path is None or not prob_path.exists():
        raise FileNotFoundError(f"Source {key} introuvable. Spec={spec}")

    df = pd.read_csv(prob_path)
    id_col = get_id_col(df, prob_path)
    proba_col = choose_col(df, PROBA_COL_PRIORITY_TEST, "proba test", prob_path)
    threshold = infer_source_threshold(root, prob_path, df, spec)

    out = pd.DataFrame({
        "ID_original": df[id_col],
        "ID_key": df[id_col].astype(str),
        key: pd.to_numeric(df[proba_col], errors="raise").astype(float),
    })

    if out["ID_key"].duplicated().any():
        raise ValueError(f"IDs dupliqués dans {prob_path}")

    info = {
        "key": key,
        "label": spec.get("label", key),
        "probabilities_path": str(prob_path),
        "id_col": id_col,
        "proba_col": proba_col,
        "threshold": float(threshold),
        "n_test": int(len(out)),
        "proba_mean": float(out[key].mean()),
        "proba_min": float(out[key].min()),
        "proba_max": float(out[key].max()),
    }
    return out, info


def load_oof_source(root: Path, out_dir: Path, key: str, spec: dict, prob_path_str: str) -> Tuple[Optional[pd.DataFrame], dict]:
    """
    Charge une OOF source et la normalise.

    Important pour ce projet :
      - certains OOF sont tweet-level : index, user_key, y_true, proba_smooth
      - Laurent peut avoir un OOF user-level : user_key, y_true, proba_final_deploy_mean
    Pour pouvoir calibrer les blends finalisés après smoothing utilisateur,
    on agrège systématiquement au niveau user_key quand user_key existe.
    """
    prob_path = Path(prob_path_str)
    oof_path = find_oof_for_source(root, prob_path, out_dir, key, spec)
    info = {"key": key, "oof_path": None, "oof_available": False}
    if oof_path is None or not oof_path.exists():
        return None, info

    try:
        df = pd.read_csv(oof_path)
        y_col = get_y_col(df, oof_path)
        if y_col is None:
            return None, {**info, "oof_path": str(oof_path), "reason": "no_y_col"}

        proba_col = choose_col(df, PROBA_COL_PRIORITY_OOF, "proba OOF", oof_path)

        # Cas idéal : on a user_key. On passe tout en user-level pour aligner
        # Laurent user-OOF, CAMU row-OOF et Cxx row-OOF proprement.
        if "user_key" in df.columns:
            tmp = pd.DataFrame({
                "user_key": df["user_key"].astype(str),
                "y_true": df[y_col].astype(float),
                key: pd.to_numeric(df[proba_col], errors="raise").astype(float),
            })
            # Par sécurité : label utilisateur = majorité / arrondi.
            g = tmp.groupby("user_key", sort=False).agg({
                "y_true": "mean",
                key: "mean",
            }).reset_index()
            g["y_true"] = (g["y_true"] >= 0.5).astype(int)
            out = g.rename(columns={"user_key": "row_key"})
        else:
            # Fallback ligne par ligne.
            if "index" in df.columns:
                row_key = df["index"].astype(str)
            else:
                row_key = pd.Series(np.arange(len(df)).astype(str), name="index")

            out = pd.DataFrame({
                "row_key": row_key,
                "y_true": df[y_col].astype(int),
                key: pd.to_numeric(df[proba_col], errors="raise").astype(float),
            })

        if out["row_key"].duplicated().any():
            return None, {**info, "oof_path": str(oof_path), "reason": "duplicate_row_key_after_normalization"}

        return out, {
            **info,
            "oof_path": str(oof_path),
            "oof_available": True,
            "oof_y_col": y_col,
            "oof_proba_col": proba_col,
            "oof_level": "user_key" if "user_key" in df.columns else "row",
            "n_oof": int(len(out)),
            "oof_mean": float(out[key].mean()),
        }
    except Exception as e:
        return None, {**info, "oof_path": str(oof_path), "reason": repr(e)}


def best_threshold(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=int)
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


def make_weighted_blend(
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

    # Test : base = premier modèle du blend.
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
            raise ValueError(f"Blend {name}: proba test manquante pour {k}")

    proba_test = np.zeros(len(test), dtype=float)
    for k, w in weights.items():
        proba_test += w * test[k].to_numpy(float)

    # OOF : si possible, seuil calibré sur OOF blend.
    threshold_method = "weighted_source_threshold"
    threshold = float(sum(weights[k] * source_infos[k]["threshold"] for k in weights))
    oof_acc = None
    oof_acc_05 = None
    n_oof = None

    if all(oof_sources.get(k) is not None for k in weights):
        base = oof_sources[first][["row_key", "y_true", first]].copy()
        ok = True
        for k in weights:
            if k == first:
                continue
            base = base.merge(
                oof_sources[k][["row_key", "y_true", k]],
                on="row_key",
                how="inner",
                suffixes=("", f"__{k}"),
            )
            # check y consistency
            if f"y_true__{k}" in base.columns:
                if not (base["y_true"] == base[f"y_true__{k}"]).all():
                    ok = False
                    break
                base = base.drop(columns=[f"y_true__{k}"])

        if ok and len(base) > 0:
            proba_oof = np.zeros(len(base), dtype=float)
            for k, w in weights.items():
                proba_oof += w * base[k].to_numpy(float)
            threshold, oof_acc = best_threshold(base["y_true"].to_numpy(int), proba_oof)
            oof_acc_05 = float(((proba_oof > 0.5).astype(int) == base["y_true"].to_numpy(int)).mean())
            n_oof = int(len(base))
            threshold_method = "oof_calibrated_blend"

    pred = (proba_test > threshold).astype(int)

    run_dir = ensure_dir(out_dir / "runs" / name)

    prob_df = pd.DataFrame({
        "ID": test["ID_original"],
        "proba_blend": proba_test,
        "threshold": threshold,
        "Prediction": pred,
    })
    for k in weights:
        prob_df[f"src__{k}"] = test[k].to_numpy(float)
        prob_df[f"weight__{k}"] = weights[k]

    prob_df.to_csv(run_dir / "probabilities.csv", index=False)
    prob_df[["ID", "Prediction"]].to_csv(run_dir / "submission.csv", index=False)

    config = {
        "order": order,
        "name": name,
        "weights": weights,
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "oof_acc": oof_acc,
        "oof_acc_05": oof_acc_05,
        "n_oof": n_oof,
        "test_positive_rate": float(pred.mean()),
        "test_proba_mean": float(proba_test.mean()),
        "test_proba_min": float(proba_test.min()),
        "test_proba_max": float(proba_test.max()),
        "sources": {k: source_infos[k] for k in weights},
    }
    write_json(run_dir / "blend_config.json", config)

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
        "test_proba_mean": float(proba_test.mean()),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=".")
    p.add_argument("--out-dir", type=str, default="final_evening15")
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
    print("[make_final_evening15_blends]")
    print(f"root    = {root}")
    print(f"out_dir = {out_dir}")
    print(f"sources = {needed}")
    print("=" * 100)

    test_sources: Dict[str, pd.DataFrame] = {}
    source_infos: Dict[str, dict] = {}
    oof_sources: Dict[str, Optional[pd.DataFrame]] = {}
    oof_infos: Dict[str, dict] = {}

    for k in needed:
        print(f"\n[source] {k}")
        spec = SOURCE_SPECS[k]
        test_df, info = load_test_source(root, out_dir, k, spec)
        test_sources[k] = test_df
        source_infos[k] = info

        # copie probas source
        src_path = Path(info["probabilities_path"])
        dst = out_dir / "inputs" / f"{k}__{safe_name(info['label'])}__probabilities.csv"
        if src_path.exists():
            copy_file(src_path, dst)
            info["copied_probabilities_to"] = str(dst)

        oof_df, oi = load_oof_source(root, out_dir, k, spec, info["probabilities_path"])
        oof_sources[k] = oof_df
        oof_infos[k] = oi
        if oi.get("oof_available"):
            oof_src = Path(oi["oof_path"])
            if oof_src.exists():
                dst_oof = out_dir / "inputs" / f"{k}__{safe_name(info['label'])}__oof_predictions.csv"
                copy_file(oof_src, dst_oof)
                oi["copied_oof_to"] = str(dst_oof)

        print(f"  probas    : {info['probabilities_path']}")
        print(f"  col       : {info['proba_col']}")
        print(f"  threshold : {info['threshold']:.6f}")
        print(f"  n_test    : {info['n_test']}")
        print(f"  mean      : {info['proba_mean']:.6f}")
        if oi.get("oof_available"):
            print(f"  oof       : {oi['oof_path']} ({oi['oof_proba_col']})")
        else:
            print(f"  oof       : unavailable ({oi.get('reason', 'not found')})")

    # ID alignment test
    ref_key = needed[0]
    ref_ids = set(test_sources[ref_key]["ID_key"])
    for k in needed:
        ids = set(test_sources[k]["ID_key"])
        if ids != ref_ids:
            raise ValueError(f"IDs test non alignés pour {k}: missing={len(ref_ids - ids)}, extra={len(ids - ref_ids)}")

    write_json(out_dir / "source_manifest.json", {"sources": source_infos, "oof": oof_infos})

    rows = []
    for i, (name, weights) in enumerate(SUBMISSION_PLAN, start=1):
        print(f"\n[make] {i:02d} {name}: {weights}")
        row = make_weighted_blend(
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
            print(f"  oof_acc  ={row['oof_acc']:.6f} (oof@0.5={row['oof_acc_05']:.6f})")

    plan_df = pd.DataFrame(rows)
    plan_df.to_csv(out_dir / "submission_plan.csv", index=False)

    print("\n" + "=" * 100)
    print(f"Done. Submission plan: {out_dir / 'submission_plan.csv'}")
    print("Runs:")
    for r in rows:
        print(f"  {r['order']:02d}. {r['run_name']} -> {r['submission']}")
    print("=" * 100)


if __name__ == "__main__":
    main()
