#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


ENSEMBLES: Dict[str, Dict[str, float]] = {
    "E_y26_y11_50_50": {
        "Y26_y11_freeze1_bigfusion": 0.50,
        "Y11_txlmr_v2_no_source_l256": 0.50,
    },
    "E_y26_y17_50_50": {
        "Y26_y11_freeze1_bigfusion": 0.50,
        "Y17_x13_like_notebook_freeze1_epochs6": 0.50,
    },
    "E_y26_y11_y17_equal": {
        "Y26_y11_freeze1_bigfusion": 1.0,
        "Y11_txlmr_v2_no_source_l256": 1.0,
        "Y17_x13_like_notebook_freeze1_epochs6": 1.0,
    },
    "E_y26_60_y11_20_y17_20": {
        "Y26_y11_freeze1_bigfusion": 0.60,
        "Y11_txlmr_v2_no_source_l256": 0.20,
        "Y17_x13_like_notebook_freeze1_epochs6": 0.20,
    },
    "E_y26_70_y11_15_y17_15": {
        "Y26_y11_freeze1_bigfusion": 0.70,
        "Y11_txlmr_v2_no_source_l256": 0.15,
        "Y17_x13_like_notebook_freeze1_epochs6": 0.15,
    },
    "E_y26_y23_50_50": {
        "Y26_y11_freeze1_bigfusion": 0.50,
        "Y23_y11_gatedfusion_freeze1": 0.50,
    },
    "E_y26_y22_y23_equal": {
        "Y26_y11_freeze1_bigfusion": 1.0,
        "Y22_y11_gatedfusion": 1.0,
        "Y23_y11_gatedfusion_freeze1": 1.0,
    },
    "E_y26_y11_y17_y23_equal": {
        "Y26_y11_freeze1_bigfusion": 1.0,
        "Y11_txlmr_v2_no_source_l256": 1.0,
        "Y17_x13_like_notebook_freeze1_epochs6": 1.0,
        "Y23_y11_gatedfusion_freeze1": 1.0,
    },
    "E_y20_y21_y22_y23_y26_equal": {
        "Y20_y11_bigfusion": 1.0,
        "Y21_y11_bigfusion_drop035": 1.0,
        "Y22_y11_gatedfusion": 1.0,
        "Y23_y11_gatedfusion_freeze1": 1.0,
        "Y26_y11_freeze1_bigfusion": 1.0,
    },
}


def find_prob_file(run_id: str, roots: List[Path]) -> Path:
    candidates = []
    for root in roots:
        candidates.append(root / run_id / "probabilities.csv")
        candidates.append(root / run_id / "probabilities_test.csv")
    for p in candidates:
        if p.exists():
            return p
    searched = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find probabilities.csv for run {run_id}. Searched:\n{searched}")


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = float(sum(weights.values()))
    if total <= 0:
        raise ValueError(f"Invalid weights: {weights}")
    return {k: float(v) / total for k, v in weights.items()}


def load_run_probs(run_id: str, roots: List[Path]) -> pd.DataFrame:
    path = find_prob_file(run_id, roots)
    df = pd.read_csv(path)
    if "ID" not in df.columns:
        raise ValueError(f"{path} has no ID column.")
    if "proba_1" not in df.columns:
        raise ValueError(f"{path} has no proba_1 column.")
    out = df[["ID", "proba_1"]].copy()
    out["ID"] = out["ID"].astype(str)
    out = out.rename(columns={"proba_1": run_id})
    return out


def make_ensemble(name: str, weights_raw: Dict[str, float], roots: List[Path], output_dir: Path, threshold: float = 0.5) -> Dict:
    weights = normalize_weights(weights_raw)
    run_ids = list(weights.keys())

    merged = None
    used_files = {}

    for run_id in run_ids:
        prob_path = find_prob_file(run_id, roots)
        used_files[run_id] = str(prob_path)
        df = load_run_probs(run_id, roots)
        merged = df if merged is None else merged.merge(df, on="ID", how="inner")

    if merged is None or len(merged) == 0:
        raise RuntimeError(f"Empty ensemble merge for {name}. Check ID columns.")

    proba = np.zeros(len(merged), dtype=np.float64)
    for run_id, w in weights.items():
        proba += w * merged[run_id].astype(float).values

    pred = (proba >= threshold).astype(int)

    ens_dir = output_dir / name
    ens_dir.mkdir(parents=True, exist_ok=True)

    prob_df = pd.DataFrame({
        "ID": merged["ID"].values,
        "proba_1": proba,
        "proba_0": 1.0 - proba,
        "Prediction": pred,
    })

    try:
        prob_df["ID"] = pd.to_numeric(prob_df["ID"])
    except Exception:
        pass

    prob_path = ens_dir / "probabilities.csv"
    sub_path = ens_dir / "submission.csv"
    cfg_path = ens_dir / "ensemble_config.json"

    prob_df.to_csv(prob_path, index=False)
    prob_df[["ID", "Prediction"]].to_csv(sub_path, index=False)

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump({
            "name": name,
            "weights_raw": weights_raw,
            "weights_normalized": weights,
            "threshold": threshold,
            "used_files": used_files,
            "n_rows": int(len(prob_df)),
            "positive_rate": float(pred.mean()),
            "proba_mean": float(proba.mean()),
            "proba_std": float(proba.std()),
            "submission_file": str(sub_path),
            "probabilities_file": str(prob_path),
        }, f, indent=2, ensure_ascii=False)

    return {
        "ensemble": name,
        "n_models": len(run_ids),
        "runs": "|".join(run_ids),
        "weights": json.dumps(weights, ensure_ascii=False),
        "n_rows": int(len(prob_df)),
        "positive_rate": float(pred.mean()),
        "proba_mean": float(proba.mean()),
        "proba_std": float(proba.std()),
        "submission_file": str(sub_path),
        "probabilities_file": str(prob_path),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", action="append", required=True, help="Dossier contenant les runs, ex: outputs_y/runs. Peut être donné plusieurs fois.")
    p.add_argument("--output-dir", type=str, default="outputs_ensembles")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--only", nargs="*", default=None, help="Optionnel: noms d'ensembles à générer seulement.")
    p.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main():
    args = parse_args()
    roots = [Path(x) for x in args.runs_root]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.only:
        requested = set(args.only)
        ensembles = {k: v for k, v in ENSEMBLES.items() if k in requested}
        missing = sorted(requested - set(ENSEMBLES))
        if missing:
            print("[warning] unknown ensemble names:", missing)
    else:
        ensembles = ENSEMBLES

    print("[roots]")
    for r in roots:
        print(" -", r)

    print(f"[ensembles] {len(ensembles)} to build")
    rows = []

    for name, weights in ensembles.items():
        print("\n" + "=" * 100)
        print("[ensemble]", name)
        print(weights)
        try:
            row = make_ensemble(name, weights, roots, output_dir, threshold=args.threshold)
            rows.append(row)
            print("[done]", row["submission_file"])
            print("[positive_rate]", row["positive_rate"])
        except Exception as e:
            print("[FAILED]", name, repr(e))
            if not args.continue_on_error:
                raise

    if rows:
        summary = pd.DataFrame(rows)
        summary_path = output_dir / "ensemble_summary.csv"
        summary.to_csv(summary_path, index=False)
        print("\n[summary]", summary_path)
        print(summary[["ensemble", "n_models", "positive_rate", "submission_file"]].to_string(index=False))
    else:
        print("[warning] no ensemble generated.")


if __name__ == "__main__":
    main()
