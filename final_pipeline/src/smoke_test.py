# -*- coding: utf-8 -*-
"""Fast smoke test: creates fake per-model probabilities and checks the final blend."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.blend_final import create_final_submission
from src.model_registry import MODEL_REGISTRY, FINAL_WEIGHTS


def _write_fake_source(out_dir: Path, model_key: str, seed: int, y_oof, user_key) -> None:
    rng = np.random.default_rng(seed)
    spec = MODEL_REGISTRY[model_key]
    run_dir = out_dir / spec["output_subdir"] / "runs" / spec["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)

    ids_test = [f"test_{i}" for i in range(8)]
    p_test = np.clip(rng.normal(0.5, 0.22, size=len(ids_test)), 0.01, 0.99)
    threshold = 0.50 + 0.02 * rng.normal()
    pred = (p_test > threshold).astype(int)
    pd.DataFrame({
        "ID": ids_test,
        "proba_final_deploy": p_test,
        "threshold": threshold,
        "Prediction": pred,
    }).to_csv(run_dir / "probabilities.csv", index=False)

    # OOF fake, with repeated user_key to exercise user-level calibration.
    n = len(y_oof)
    y = np.asarray(y_oof, dtype=int)
    p_oof = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.18, size=n), 0.01, 0.99)
    pd.DataFrame({
        "index": np.arange(n),
        "user_key": list(user_key),
        "y_true": y,
        "proba_final_deploy": p_oof,
    }).to_csv(run_dir / "oof_predictions.csv", index=False)


def run_smoke(out_dir: str | Path = "smoke_outputs") -> Path:
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[smoke] creating fake model outputs in {out_dir}")
    rng = np.random.default_rng(12345)
    y_oof = rng.integers(0, 2, size=20)
    user_key = [f"u_{i//2}" for i in range(20)]
    for i, model_key in enumerate(FINAL_WEIGHTS, start=1):
        _write_fake_source(out_dir, model_key, seed=100 + i, y_oof=y_oof, user_key=user_key)

    sub = create_final_submission(out_dir=out_dir, blend_dir=out_dir / "final_blend", clean=True)
    df = pd.read_csv(sub)
    assert list(df.columns) == ["ID", "Prediction"], list(df.columns)
    assert len(df) == 8, len(df)
    assert set(df["Prediction"].unique()).issubset({0, 1})
    print(f"[smoke] OK: {sub}")
    return sub


if __name__ == "__main__":
    run_smoke()
