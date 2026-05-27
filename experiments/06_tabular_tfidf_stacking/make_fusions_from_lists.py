#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
make_fusions_from_lists.py

Utilisation prévue :
1) Tu modifies uniquement la section "À MODIFIER" en haut.
2) Tu lances sans arguments :

    python make_fusions_from_lists.py

Le script :
- cherche automatiquement tous les probabilities.csv dans les sous-dossiers ;
- accepte des codes courts comme "Y26", "Y31", "Y11" ;
- construit toutes les fusions listées dans FUSIONS ;
- écrit pour chaque fusion :
    outputs_manual_ensembles/<nom>/submission.csv
    outputs_manual_ensembles/<nom>/probabilities.csv
    outputs_manual_ensembles/<nom>/fusion_config.json

Exemple de fusion uniforme :
    "E_y31_y26_y11_y17": ["Y31", "Y26", "Y11", "Y17"]

Exemple de fusion pondérée :
    "E_y31_40_y26_30_y11_15_y17_15": {
        "models": ["Y31", "Y26", "Y11", "Y17"],
        "weights": [0.40, 0.30, 0.15, 0.15],
    }
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


# ============================================================
# À MODIFIER
# ============================================================

# "." cherche partout sous le dossier courant.
# Tu peux aussi mettre ["outputs_y/runs", "outputs_y_fusion/runs"] si tu veux limiter.
SEARCH_ROOTS = ["./runs_4_et_demi", "./downloaded_runs", "camembert"]

OUTPUT_DIR = "outputs_manual_ensembles"

# Seuil Kaggle classique.
THRESHOLD = 0.5

# Ignore automatiquement les dossiers d'ensembles existants pour ne pas refusionner des fusions.
IGNORED_DIR_KEYWORDS = {
    "outputs_ensembles",
    "outputs_manual_ensembles",
    "ensembles",
    "ensemble",
    "fusion_probas"
}

# Mets toutes tes fusions ici.
# Syntaxes acceptées :
#
# 1) moyenne uniforme :
# "nom_fusion": ["Y31", "Y26", "Y11", "Y17"]
#
# 2) moyenne pondérée :
# "nom_fusion": {
#     "models": ["Y31", "Y26", "Y11", "Y17"],
#     "weights": [0.40, 0.30, 0.15, 0.15],
# }
#
FUSIONS = {
    "E_cbagg45_deep45_cam10": {
        "models": [
            "TAB_CB_v3_aggressive_depth6",
            "E_y26_y11_y17_equal",
            "CAM_Y11_like_v2_no_source_l256",
        ],
        "weights": [0.45, 0.45, 0.10],
    },

    "E_cbsafe45_deep45_cam10": {
        "models": [
            "TAB_CB_v3_safe_depth6",
            "E_y26_y11_y17_equal",
            "CAM_Y11_like_v2_no_source_l256",
        ],
        "weights": [0.45, 0.45, 0.10],
    },

    "E_cbagg40_deep45_cam15": {
        "models": [
            "TAB_CB_v3_aggressive_depth6",
            "E_y26_y11_y17_equal",
            "CAM_Y11_like_v2_no_source_l256",
        ],
        "weights": [0.40, 0.45, 0.15],
    },

    "E_deep80_cam20": {
        "models": [
            "E_y26_y11_y17_equal",
            "CAM_Y11_like_v2_no_source_l256",
        ],
        "weights": [0.80, 0.20],
    },

    "E_cbsafe25_cbagg25_deep40_cam10": {
        "models": [
            "TAB_CB_v3_safe_depth6",
            "TAB_CB_v3_aggressive_depth6",
            "E_y26_y11_y17_equal",
            "CAM_Y11_like_v2_no_source_l256",
        ],
        "weights": [0.25, 0.25, 0.40, 0.10],
    },
}
# ============================================================
# Code
# ============================================================

def find_probability_files(search_roots: List[str], output_dir: str) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    output_path = Path(output_dir).resolve()

    for root in search_roots:
        root_path = Path(root)
        if not root_path.exists():
            print(f"[warning] search root does not exist: {root_path}")
            continue

        for p in root_path.rglob("probabilities.csv"):
            try:
                resolved = p.resolve()

                if output_path in resolved.parents:
                    continue

                parent_names = {q.name for q in resolved.parents}
                if parent_names & IGNORED_DIR_KEYWORDS:
                    continue
            except Exception:
                pass

            run_id = p.parent.name

            if run_id in found:
                print(f"[warning] duplicate run_id={run_id}")
                print(f"          kept    : {found[run_id]}")
                print(f"          ignored : {p}")
            else:
                found[run_id] = p

    return dict(sorted(found.items()))


def resolve_model_code(code: str, index: Dict[str, Path]) -> Tuple[str, Path]:
    """
    Résout un code court vers un probabilities.csv.

    Exemples :
      Y26 -> Y26_y11_freeze1_bigfusion
      Y31 -> Y31_y26_hidden768

    Si le code est ambigu, le script s'arrête avec la liste des candidats.
    """
    code = str(code).strip()

    if code in index:
        return code, index[code]

    # Match préfixe propre : Y26 matche Y26_...
    prefix_matches = [
        (run_id, path)
        for run_id, path in index.items()
        if run_id == code or run_id.startswith(code + "_")
    ]

    if len(prefix_matches) == 1:
        return prefix_matches[0]

    if len(prefix_matches) > 1:
        print(f"\n[ERROR] Code ambigu par préfixe: {code}")
        print("Candidats :")
        for run_id, path in prefix_matches:
            print(f"  {run_id} -> {path}")
        print("\nUtilise un code plus précis.")
        raise SystemExit(1)

    # Match substring unique.
    sub_matches = [
        (run_id, path)
        for run_id, path in index.items()
        if code in run_id
    ]

    if len(sub_matches) == 1:
        return sub_matches[0]

    if len(sub_matches) > 1:
        print(f"\n[ERROR] Code ambigu par substring: {code}")
        print("Candidats :")
        for run_id, path in sub_matches:
            print(f"  {run_id} -> {path}")
        print("\nUtilise un code plus précis.")
        raise SystemExit(1)

    print(f"\n[ERROR] Aucun run trouvé pour code: {code}")
    print("\nRuns disponibles :")
    for run_id in index:
        print("  ", run_id)
    raise SystemExit(1)


def read_probs(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    required = {"ID", "proba_1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} ne contient pas les colonnes nécessaires: {missing}")

    out = df[["ID", "proba_1"]].copy()
    out["ID"] = out["ID"].astype(str)
    out["proba_1"] = pd.to_numeric(out["proba_1"], errors="raise")
    return out


def normalize_fusion_spec(
    fusion_name: str,
    spec: Union[List[str], Dict[str, List[Union[str, float]]]],
) -> Tuple[List[str], Optional[List[float]]]:
    if isinstance(spec, list):
        return [str(x) for x in spec], None

    if isinstance(spec, dict):
        if "models" not in spec:
            raise ValueError(f"{fusion_name}: dict spec must contain 'models'.")
        models = [str(x) for x in spec["models"]]
        weights = spec.get("weights", None)
        if weights is not None:
            weights = [float(x) for x in weights]
        return models, weights

    raise TypeError(f"{fusion_name}: invalid fusion spec type: {type(spec)}")


def make_weights(n: int, weights: Optional[List[float]]) -> np.ndarray:
    if weights is None:
        return np.ones(n, dtype=float) / n

    if len(weights) != n:
        raise ValueError(f"Le nombre de poids ({len(weights)}) doit être égal au nombre de modèles ({n}).")

    w = np.asarray(weights, dtype=float)

    if np.any(w < 0):
        raise ValueError("Les poids doivent être positifs.")
    if w.sum() <= 0:
        raise ValueError("La somme des poids doit être > 0.")

    return w / w.sum()


def fuse_one(
    fusion_name: str,
    model_codes: List[str],
    weights: Optional[List[float]],
    index: Dict[str, Path],
    output_dir: str,
) -> Dict[str, str]:
    resolved = [resolve_model_code(code, index) for code in model_codes]
    run_ids = [r for r, _ in resolved]
    paths = [p for _, p in resolved]
    w = make_weights(len(paths), weights)

    print("\n" + "=" * 100)
    print(f"[fusion] {fusion_name}")
    print("=" * 100)
    for code, run_id, path, wi in zip(model_codes, run_ids, paths, w):
        print(f"  {code:12s} -> {wi:.4f}  {run_id}")
        print(f"                  {path}")

    dfs = [read_probs(p) for p in paths]

    base = dfs[0][["ID"]].copy()
    base_ids = base["ID"].tolist()

    probas = []
    for run_id, df in zip(run_ids, dfs):
        df = df.set_index("ID").reindex(base_ids)
        if df["proba_1"].isna().any():
            missing = df[df["proba_1"].isna()].index[:10].tolist()
            raise ValueError(f"IDs manquants dans {run_id}: {missing}")
        probas.append(df["proba_1"].to_numpy(dtype=float))

    p = np.zeros_like(probas[0], dtype=float)
    for wi, pi in zip(w, probas):
        p += wi * pi

    pred = (p >= THRESHOLD).astype(int)

    out_dir = Path(output_dir) / fusion_name
    out_dir.mkdir(parents=True, exist_ok=True)

    prob_df = pd.DataFrame({
        "ID": base["ID"],
        "proba_1": p,
        "proba_0": 1.0 - p,
        "Prediction": pred,
    })

    sub_df = prob_df[["ID", "Prediction"]]

    prob_path = out_dir / "probabilities.csv"
    sub_path = out_dir / "submission.csv"
    cfg_path = out_dir / "fusion_config.json"

    prob_df.to_csv(prob_path, index=False)
    sub_df.to_csv(sub_path, index=False)

    cfg = {
        "fusion_name": fusion_name,
        "input_codes": model_codes,
        "resolved_models": run_ids,
        "weights": w.tolist(),
        "paths": [str(p) for p in paths],
        "threshold": THRESHOLD,
        "n_rows": int(len(prob_df)),
    }

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    print("[done]")
    print(f"  submission    : {sub_path}")
    print(f"  probabilities : {prob_path}")
    print(f"  config        : {cfg_path}")

    return {
        "fusion_name": fusion_name,
        "n_models": str(len(run_ids)),
        "input_codes": " | ".join(model_codes),
        "resolved_models": " | ".join(run_ids),
        "weights": " | ".join(f"{x:.6f}" for x in w),
        "submission": str(sub_path),
        "probabilities": str(prob_path),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--list",
        action="store_true",
        help="Liste les runs trouvés puis quitte.",
    )
    p.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Ne génère que certaines fusions par nom.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    index = find_probability_files(SEARCH_ROOTS, OUTPUT_DIR)

    if not index:
        raise SystemExit("[ERROR] Aucun probabilities.csv trouvé.")

    print(f"[found] {len(index)} runs with probabilities.csv")

    if args.list:
        print("\nRuns trouvés :")
        for run_id, path in index.items():
            print(f"  {run_id:55s} {path}")
        return

    selected = FUSIONS
    if args.only:
        requested = set(args.only)
        missing = requested - set(FUSIONS.keys())
        if missing:
            print(f"[ERROR] Unknown fusions: {sorted(missing)}")
            print("Fusions available:")
            for k in FUSIONS:
                print("  ", k)
            raise SystemExit(1)
        selected = {k: v for k, v in FUSIONS.items() if k in requested}

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for fusion_name, spec in selected.items():
        model_codes, weights = normalize_fusion_spec(fusion_name, spec)
        row = fuse_one(
            fusion_name=fusion_name,
            model_codes=model_codes,
            weights=weights,
            index=index,
            output_dir=OUTPUT_DIR,
        )
        summary_rows.append(row)

    summary_path = Path(OUTPUT_DIR) / "fusion_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    print("\n" + "=" * 100)
    print("[all done]")
    print(f"summary: {summary_path}")
    print("=" * 100)


if __name__ == "__main__":
    main()


