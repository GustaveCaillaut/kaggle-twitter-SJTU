#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_laurent_blends_v1.py

À mettre/lancer à la RACINE du projet.

Objectif :
  - retrouver automatiquement les fichiers probabilities.csv nécessaires dans tout le projet ;
  - copier les probas sources dans un dossier propre ;
  - créer une dizaine de blends autour du modèle Laurent calibré ;
  - écrire pour chaque blend :
      laurent_blends_v1/runs/<blend_name>/probabilities.csv
      laurent_blends_v1/runs/<blend_name>/submission.csv

Hypothèse de départ :
  le run Laurent est ici :
      laurent_user_pipeline_csv_v1/res_code_laurent_v1/probabilities.csv

Les autres modèles sont cherchés récursivement par nom de dossier :
  E_cbsafe40_deep35_camnew25 ou E_cbsafe40_deep40_camnew20
  E_y26_y11_y17_equal
  SWEEP_CAM_Y11bal_meta256_head512_lr5e6_headlr5e4_freeze1

Lancement :
  python make_laurent_blends_v1.py

Optionnel :
  python make_laurent_blends_v1.py --threshold 0.55
  python make_laurent_blends_v1.py --root . --out-dir laurent_blends_v1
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
# Config : modèles sources
# ============================================================

MODEL_SPECS = {
    # Modèle Laurent : chemin fixe.
    "LAURENT": {
        "kind": "fixed",
        "path": Path("laurent_user_pipeline_csv_v1/res_code_laurent_v1/probabilities.csv"),
        "preferred_cols": ["proba_final_deploy", "proba_influencer", "proba_1"],
    },

    # Notre meilleur blend public 0.847.
    # On privilégie la variante 40/35/25 car elle a matché 0.847 aussi,
    # sinon on prend l'ancien meilleur 40/40/20.
    "BEST": {
        "kind": "search",
        "candidates": [
            "E_cbsafe40_deep35_camnew25",
            "E_cbsafe40_deep40_camnew20",
        ],
        "preferred_cols": ["proba_1", "proba_blend", "proba_final_deploy", "proba"],
    },

    # Ensemble deep Twitter-XLM-R principal.
    "DEEP": {
        "kind": "search",
        "candidates": [
            "E_y26_y11_y17_equal",
        ],
        "preferred_cols": ["proba_1", "proba_blend", "proba_final_deploy", "proba"],
    },

    # Meilleur CamemBERT-base sweep.
    "CAM": {
        "kind": "search",
        "candidates": [
            "SWEEP_CAM_Y11bal_meta256_head512_lr5e6_headlr5e4_freeze1",
        ],
        "preferred_cols": ["proba_1", "proba_blend", "proba_final_deploy", "proba"],
    },
}


# ============================================================
# Config : 10 blends à soumettre
# ============================================================

BLENDS = {
    # Très conservateurs : Laurent domine largement.
    "L96_best04_tLaurent": {"LAURENT": 0.96, "BEST": 0.04},
    "L94_best06_tLaurent": {"LAURENT": 0.94, "BEST": 0.06},
    "L92_best08_tLaurent": {"LAURENT": 0.92, "BEST": 0.08},
    "L90_best10_tLaurent": {"LAURENT": 0.90, "BEST": 0.10},
    "L88_best12_tLaurent": {"LAURENT": 0.88, "BEST": 0.12},

    # Tester si notre ensemble deep apporte une diversité utile.
    "L92_deep08_tLaurent": {"LAURENT": 0.92, "DEEP": 0.08},
    "L90_deep10_tLaurent": {"LAURENT": 0.90, "DEEP": 0.10},

    # Tester si le CamemBERT-base optimisé apporte un complément texte.
    "L92_cam08_tLaurent": {"LAURENT": 0.92, "CAM": 0.08},
    "L90_cam10_tLaurent": {"LAURENT": 0.90, "CAM": 0.10},

    # Mélange deep + Cam sans remettre trop de metadata redondantes.
    "L86_deep08_cam06_tLaurent": {"LAURENT": 0.86, "DEEP": 0.08, "CAM": 0.06},
}


# ============================================================
# Helpers
# ============================================================

def read_json_if_exists(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_threshold(root: Path, fallback: float = 0.55) -> float:
    bundle_path = root / "laurent_user_pipeline_csv_v1/res_code_laurent_v1/bundle.json"
    bundle = read_json_if_exists(bundle_path)

    # Selon les versions, le seuil peut être stocké sous divers noms.
    for key in ["threshold", "calibrated_threshold", "deploy_threshold"]:
        if key in bundle:
            try:
                return float(bundle[key])
            except Exception:
                pass

    # Parfois dans une sous-structure.
    for key in ["config", "predict_config", "final_config"]:
        if isinstance(bundle.get(key), dict):
            for th_key in ["threshold", "calibrated_threshold", "deploy_threshold"]:
                if th_key in bundle[key]:
                    try:
                        return float(bundle[key][th_key])
                    except Exception:
                        pass

    return fallback


def iter_probability_files(root: Path, out_dir: Path) -> List[Path]:
    """Récupère tous les probabilities.csv du projet, en évitant le dossier de sortie."""
    files = []
    root = root.resolve()
    out_dir_resolved = out_dir.resolve()

    skip_parts = {
        ".git",
        "__pycache__",
        ".ipynb_checkpoints",
    }

    for p in root.rglob("probabilities.csv"):
        rp = p.resolve()
        if out_dir_resolved in rp.parents:
            continue
        if any(part in skip_parts for part in p.parts):
            continue
        files.append(p)

    return sorted(files, key=lambda x: str(x))


def choose_col(df: pd.DataFrame, preferred: List[str], model_key: str, path: Path) -> str:
    for c in preferred:
        if c in df.columns:
            return c

    generic = [
        "proba_final_deploy",
        "proba_influencer",
        "proba_1",
        "proba",
        "probability",
        "pred_proba",
        "prediction_proba",
        "score",
    ]
    for c in generic:
        if c in df.columns:
            return c

    numeric_cols = [
        c for c in df.columns
        if c not in {"ID", "challenge_id", "Prediction"}
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    raise ValueError(
        f"Impossible de trouver une colonne de probabilité pour {model_key} dans {path}.\n"
        f"Colonnes disponibles: {list(df.columns)}\n"
        f"Colonnes numériques candidates: {numeric_cols}"
    )


def get_id_col(df: pd.DataFrame, path: Path) -> str:
    if "ID" in df.columns:
        return "ID"
    if "challenge_id" in df.columns:
        return "challenge_id"
    raise ValueError(f"Aucune colonne ID/challenge_id trouvée dans {path}. Colonnes={list(df.columns)}")


def find_prob_file_for_model(root: Path, out_dir: Path, model_key: str, spec: dict) -> Tuple[Path, str]:
    """
    Retourne (path, actual_name).
    actual_name = nom réel trouvé, utile si BEST choisit une des variantes.
    """
    if spec["kind"] == "fixed":
        p = root / spec["path"]
        if not p.exists():
            raise FileNotFoundError(f"Fichier fixe introuvable pour {model_key}: {p}")
        return p, model_key

    candidates = spec["candidates"]
    all_probs = iter_probability_files(root, out_dir)

    # 1) Match exact sur le nom du dossier parent.
    for cand in candidates:
        exact = [p for p in all_probs if p.parent.name == cand]
        if exact:
            return sorted(exact, key=lambda x: len(str(x)))[0], cand

    # 2) Match plus souple : le nom du run apparaît dans le chemin.
    for cand in candidates:
        soft = [p for p in all_probs if cand in str(p)]
        if soft:
            return sorted(soft, key=lambda x: len(str(x)))[0], cand

    raise FileNotFoundError(
        f"Impossible de trouver probabilities.csv pour {model_key}.\n"
        f"Candidats cherchés: {candidates}\n"
        f"Nombre de probabilities.csv trouvés dans le projet: {len(all_probs)}"
    )


def load_source_model(root: Path, out_dir: Path, model_key: str, spec: dict) -> Tuple[pd.DataFrame, dict]:
    path, actual_name = find_prob_file_for_model(root, out_dir, model_key, spec)
    df = pd.read_csv(path)

    id_col = get_id_col(df, path)
    proba_col = choose_col(df, spec.get("preferred_cols", []), model_key, path)

    out = pd.DataFrame({
        "ID_original": df[id_col],
        "ID_key": df[id_col].astype(str),
        model_key: pd.to_numeric(df[proba_col], errors="raise").astype(float),
    })

    if out["ID_key"].duplicated().any():
        dup = out.loc[out["ID_key"].duplicated(), "ID_key"].head().tolist()
        raise ValueError(f"IDs dupliqués pour {model_key} dans {path}: exemples={dup}")

    info = {
        "model_key": model_key,
        "actual_name": actual_name,
        "path": str(path),
        "id_col": id_col,
        "proba_col": proba_col,
        "n_rows": int(len(out)),
        "proba_min": float(out[model_key].min()),
        "proba_max": float(out[model_key].max()),
        "proba_mean": float(out[model_key].mean()),
    }
    return out, info


def copy_source_file(src: Path, dst_dir: Path, model_key: str, actual_name: str) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    safe_actual = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in actual_name)
    dst = dst_dir / f"{model_key}__{safe_actual}__probabilities.csv"
    shutil.copy2(src, dst)
    return dst


def make_submission_for_blend(
    blend_name: str,
    weights: Dict[str, float],
    sources: Dict[str, pd.DataFrame],
    source_infos: Dict[str, dict],
    threshold: float,
    out_dir: Path,
) -> dict:
    # Normalisation défensive.
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"Poids invalides pour {blend_name}: {weights}")
    weights = {k: v / total for k, v in weights.items()}

    # Base = Laurent pour préserver l'ordre et le format ID.
    base = sources["LAURENT"][["ID_original", "ID_key", "LAURENT"]].copy()

    for model_key in weights:
        if model_key == "LAURENT":
            continue
        if model_key not in sources:
            raise KeyError(f"Source manquante pour {model_key} dans blend {blend_name}")
        base = base.merge(
            sources[model_key][["ID_key", model_key]],
            on="ID_key",
            how="left",
            validate="one_to_one",
        )
        if base[model_key].isna().any():
            n_na = int(base[model_key].isna().sum())
            raise ValueError(f"{n_na} IDs sans proba {model_key} dans blend {blend_name}")

    proba = np.zeros(len(base), dtype=float)
    for model_key, w in weights.items():
        proba += w * base[model_key].to_numpy(dtype=float)

    run_dir = out_dir / "runs" / blend_name
    run_dir.mkdir(parents=True, exist_ok=True)

    proba_df = pd.DataFrame({
        "ID": base["ID_original"],
        "proba_blend": proba,
        "threshold": threshold,
        "Prediction": (proba > threshold).astype(int),
    })

    # Ajoute les probas sources pour audit.
    for model_key in weights:
        proba_df[f"src__{model_key}"] = base[model_key].to_numpy(dtype=float)

    # Ajoute les poids.
    for model_key, w in weights.items():
        proba_df[f"weight__{model_key}"] = w

    sub_df = proba_df[["ID", "Prediction"]]

    proba_path = run_dir / "probabilities.csv"
    sub_path = run_dir / "submission.csv"
    config_path = run_dir / "blend_config.json"

    proba_df.to_csv(proba_path, index=False)
    sub_df.to_csv(sub_path, index=False)

    config = {
        "blend_name": blend_name,
        "weights": weights,
        "threshold": threshold,
        "source_infos": {k: source_infos[k] for k in weights},
        "n_rows": int(len(proba_df)),
        "positive_rate": float(proba_df["Prediction"].mean()),
        "proba_mean": float(proba_df["proba_blend"].mean()),
        "proba_min": float(proba_df["proba_blend"].min()),
        "proba_max": float(proba_df["proba_blend"].max()),
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    return {
        "blend_name": blend_name,
        "run_dir": str(run_dir),
        "submission": str(sub_path),
        "probabilities": str(proba_path),
        "threshold": threshold,
        "positive_rate": float(proba_df["Prediction"].mean()),
        "proba_mean": float(proba_df["proba_blend"].mean()),
        "weights": json.dumps(weights, ensure_ascii=False),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=".", help="Racine du projet.")
    p.add_argument("--out-dir", type=str, default="laurent_blends_v1", help="Dossier de sortie.")
    p.add_argument("--threshold", type=float, default=None, help="Seuil à utiliser. Par défaut: seuil Laurent lu dans bundle.json, fallback 0.55.")
    p.add_argument("--clean", action="store_true", help="Supprime le dossier out-dir avant de régénérer.")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    out_dir = (root / args.out_dir).resolve()

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    threshold = args.threshold
    if threshold is None:
        threshold = infer_threshold(root, fallback=0.55)

    print("=" * 100)
    print("[make_laurent_blends_v1]")
    print(f"root      = {root}")
    print(f"out_dir   = {out_dir}")
    print(f"threshold = {threshold:.6f}")
    print("=" * 100)

    # Charge toutes les sources nécessaires.
    sources: Dict[str, pd.DataFrame] = {}
    source_infos: Dict[str, dict] = {}

    for model_key, spec in MODEL_SPECS.items():
        df, info = load_source_model(root, out_dir, model_key, spec)
        sources[model_key] = df
        source_infos[model_key] = info

        copied = copy_source_file(Path(info["path"]), inputs_dir, model_key, info["actual_name"])
        info["copied_to"] = str(copied)

        print(f"[source] {model_key}")
        print(f"  actual     : {info['actual_name']}")
        print(f"  path       : {info['path']}")
        print(f"  proba_col  : {info['proba_col']}")
        print(f"  n_rows     : {info['n_rows']}")
        print(f"  mean/min/max: {info['proba_mean']:.5f} / {info['proba_min']:.5f} / {info['proba_max']:.5f}")

    # Vérifie alignement ID avec Laurent.
    laurent_ids = set(sources["LAURENT"]["ID_key"])
    for model_key, df in sources.items():
        ids = set(df["ID_key"])
        if ids != laurent_ids:
            missing = len(laurent_ids - ids)
            extra = len(ids - laurent_ids)
            raise ValueError(f"IDs non alignés pour {model_key}: missing={missing}, extra={extra}")

    # Sauve le manifest sources.
    with open(out_dir / "source_manifest.json", "w", encoding="utf-8") as f:
        json.dump(source_infos, f, indent=2, ensure_ascii=False)

    # Crée les blends.
    rows = []
    for blend_name, weights in BLENDS.items():
        print(f"\n[blend] {blend_name}: {weights}")
        row = make_submission_for_blend(
            blend_name=blend_name,
            weights=weights,
            sources=sources,
            source_infos=source_infos,
            threshold=threshold,
            out_dir=out_dir,
        )
        rows.append(row)
        print(f"  positive_rate={row['positive_rate']:.5f}")
        print(f"  submission={row['submission']}")

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "blend_manifest.csv", index=False)

    print("\n" + "=" * 100)
    print(f"Done. Manifest: {out_dir / 'blend_manifest.csv'}")
    print("Runs à submit :")
    for name in BLENDS:
        print(f"  {out_dir / 'runs' / name}")
    print("=" * 100)


if __name__ == "__main__":
    main()
