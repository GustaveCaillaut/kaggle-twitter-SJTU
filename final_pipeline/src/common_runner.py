# -*- coding: utf-8 -*-
"""Small subprocess helpers used by the model wrapper files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

from src.model_registry import MODEL_REGISTRY


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent

# The training scripts are the campaign scripts used during the competition.
# They live with their experiment phase instead of being copied here.
USER_LEVEL_DIR = REPO_ROOT / "experiments" / "07_user_level"
LEGACY_TRANSFORMER = REPO_ROOT / "experiments" / "08_user_level_transformers" / "run_user_transformer_campaign_v1.py"
LEGACY_CLASSICAL = USER_LEVEL_DIR / "campaign_user_level_v1.py"


def _as_str_list(items: Iterable[object]) -> List[str]:
    return [str(x) for x in items]


def run_command(cmd: Sequence[object], *, cwd: Path | None = None, dry_run: bool = False) -> None:
    cmd_s = _as_str_list(cmd)
    print("\n" + "=" * 100)
    print("[cmd]", " ".join(cmd_s))
    print("[cwd]", str(cwd or PACKAGE_ROOT))
    print("=" * 100)
    if dry_run:
        print("[dry-run] command not executed")
        return
    subprocess.run(cmd_s, cwd=str(cwd or PACKAGE_ROOT), check=True)


def train_transformer_model(model_key: str, args) -> None:
    spec = MODEL_REGISTRY[model_key]
    out_dir = Path(args.out_dir).resolve() / spec["output_subdir"]

    cmd: List[object] = [
        sys.executable,
        LEGACY_TRANSFORMER,
        "--data-dir", Path(args.data_dir).resolve(),
        "--out-dir", out_dir,
        "--folds", args.folds,
        "--seed", args.seed,
        "--only-run", spec["run_id"],
    ]
    if args.epochs is not None:
        cmd += ["--epochs", args.epochs]
    if args.batch_size is not None:
        cmd += ["--batch-size", args.batch_size]
    if args.grad_accum_steps is not None:
        cmd += ["--grad-accum-steps", args.grad_accum_steps]
    if args.limit is not None:
        cmd += ["--limit", args.limit]
    if args.offline:
        cmd += ["--offline"]
    if args.save_models:
        cmd += ["--save-models"]
    if args.force:
        cmd += ["--force"]

    run_command(cmd, cwd=PACKAGE_ROOT, dry_run=args.dry_run)


def train_classical_model(model_key: str, args) -> None:
    spec = MODEL_REGISTRY[model_key]
    out_dir = Path(args.out_dir).resolve() / spec["output_subdir"]

    cmd: List[object] = [
        sys.executable,
        LEGACY_CLASSICAL,
        "--root", USER_LEVEL_DIR,
        "--data-dir", Path(args.data_dir).resolve(),
        "--out-dir", out_dir,
        "--seed", args.seed,
        "--only", spec["run_id"],
    ]
    if args.force:
        cmd += ["--force"]

    # campaign_user_level_v1.py has no --limit option. For quick checks,
    # use `python run_pipeline.py --mode smoke` instead.
    run_command(cmd, cwd=PACKAGE_ROOT, dry_run=args.dry_run)


def expected_probabilities_path(out_dir: str | Path, model_key: str) -> Path:
    spec = MODEL_REGISTRY[model_key]
    return Path(out_dir).resolve() / spec["output_subdir"] / "runs" / spec["run_id"] / "probabilities.csv"
