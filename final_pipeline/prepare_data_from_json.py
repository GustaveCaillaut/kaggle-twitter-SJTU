#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prepare_data_from_json.py

Converts the raw competition JSONL files into the CSV files used by the
reproduction pipeline.

Default inputs:
    data/train.jsonl
    data/kaggle_test.jsonl

Default outputs:
    data/X_train.csv
    data/y_train.csv
    data/X_kaggle.csv
    data/X_train_sample.csv
    data/y_train_sample.csv

Same logic as the baseline notebook (experiments/01_baseline/baseline.ipynb):
    - read JSON Lines with pandas
    - flatten nested fields with pandas.json_normalize
    - move the label into y_train
    - build full_text from extended_tweet.full_text when available,
      otherwise from text
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from pandas import json_normalize


TEXT_COL = "text"
EXTENDED_TEXT_COL = "extended_tweet.full_text"


def read_jsonl_flat(path: Path) -> pd.DataFrame:
    """Read a JSONL file and flatten nested fields into dotted columns."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_json(path, lines=True)
    # Same method as the baseline notebook:
    # convert to records, then json_normalize.
    flat = json_normalize(df.to_dict(orient="records"))
    return flat


def build_full_text(df: pd.DataFrame) -> pd.Series:
    """
    Rebuild the main tweet text.

    For truncated tweets the full text is stored in
    extended_tweet.full_text. Otherwise, use text.
    """
    if TEXT_COL in df.columns:
        base = df[TEXT_COL].fillna("").astype(str)
    else:
        base = pd.Series([""] * len(df), index=df.index, dtype="object")

    if EXTENDED_TEXT_COL not in df.columns:
        return base

    ext = df[EXTENDED_TEXT_COL]
    has_ext = ext.notna() & (ext.astype(str).str.len() > 0)
    out = base.copy()
    out.loc[has_ext] = ext.loc[has_ext].astype(str)
    return out


def pick_label_column(df: pd.DataFrame, preferred: str = "label") -> str:
    """Find the label column in the training data."""
    candidates = [preferred, "target", "y", "Y", "Prediction"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        "Could not find the label column. "
        f"Available columns: {list(df.columns)}"
    )


def pick_id_column(df: pd.DataFrame) -> Optional[str]:
    """Find the Kaggle ID column, if present."""
    for col in ["challenge_id", "ID", "id"]:
        if col in df.columns:
            return col
    return None


def assert_no_overlap_columns(x_train: pd.DataFrame, y_train: pd.DataFrame) -> None:
    """Make sure the target did not end up in X_train by accident."""
    for bad in ["label", "target", "y", "Y", "Prediction"]:
        if bad in x_train.columns and bad not in {"challenge_id", "ID", "id"}:
            raise AssertionError(f"Target column {bad!r} is still in X_train.")


def write_csv(df: pd.DataFrame, path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"{path} already exists. Pass --overwrite to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def prepare(
    data_dir: Path,
    train_json: Path,
    test_json: Path,
    overwrite: bool,
    sample_n: int,
) -> None:
    print("=" * 80)
    print("[prepare_data_from_json]")
    print(f"data_dir   : {data_dir}")
    print(f"train_json : {train_json}")
    print(f"test_json  : {test_json}")
    print("=" * 80)

    train_data = read_jsonl_flat(train_json)
    kaggle_data = read_jsonl_flat(test_json)

    label_col = pick_label_column(train_data)
    id_col_train = pick_id_column(train_data)
    id_col_test = pick_id_column(kaggle_data)

    print(f"Train shape raw flat : {train_data.shape}")
    print(f"Test shape raw flat  : {kaggle_data.shape}")
    print(f"Label column         : {label_col}")
    print(f"Train id column      : {id_col_train}")
    print(f"Test id column       : {id_col_test}")

    x_train = train_data.drop(columns=[label_col]).copy()
    y_cols = [label_col]
    if id_col_train is not None and id_col_train in train_data.columns:
        y_cols.append(id_col_train)
    y_train = train_data[y_cols].copy()

    x_kaggle = kaggle_data.copy()

    # Same transformation as in baseline.ipynb.
    x_train["full_text"] = build_full_text(x_train)
    x_kaggle["full_text"] = build_full_text(x_kaggle)

    assert_no_overlap_columns(x_train, y_train)

    write_csv(x_train, data_dir / "X_train.csv", overwrite=overwrite)
    write_csv(y_train, data_dir / "y_train.csv", overwrite=overwrite)
    write_csv(x_kaggle, data_dir / "X_kaggle.csv", overwrite=overwrite)

    if sample_n and sample_n > 0:
        write_csv(x_train.head(sample_n), data_dir / "X_train_sample.csv", overwrite=overwrite)
        write_csv(y_train.head(sample_n), data_dir / "y_train_sample.csv", overwrite=overwrite)

    print("\nFiles written:")
    for name in ["X_train.csv", "y_train.csv", "X_kaggle.csv", "X_train_sample.csv", "y_train_sample.csv"]:
        p = data_dir / name
        if p.exists():
            print(f"  - {p} ({p.stat().st_size / 1024:.1f} KiB)")

    print("\nSummary:")
    print(f"  X_train  : {x_train.shape}")
    print(f"  y_train  : {y_train.shape}")
    print(f"  X_kaggle : {x_kaggle.shape}")
    print(f"  full_text train empty rate  : {(x_train['full_text'].astype(str).str.len() == 0).mean():.4f}")
    print(f"  full_text kaggle empty rate : {(x_kaggle['full_text'].astype(str).str.len() == 0).mean():.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert train.jsonl and kaggle_test.jsonl into the CSV files used by the final pipeline."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Folder holding the JSONL files and receiving the CSV files. Default: data",
    )
    parser.add_argument(
        "--train-json",
        type=Path,
        default=None,
        help="Explicit path to train.jsonl. Default: <data-dir>/train.jsonl",
    )
    parser.add_argument(
        "--test-json",
        type=Path,
        default=None,
        help="Explicit path to kaggle_test.jsonl. Default: <data-dir>/kaggle_test.jsonl",
    )
    parser.add_argument(
        "--sample-n",
        type=int,
        default=100,
        help="Number of rows in the sample files. Use 0 to skip them.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing CSV files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    train_json = args.train_json or (data_dir / "train.jsonl")
    test_json = args.test_json or (data_dir / "kaggle_test.jsonl")

    prepare(
        data_dir=data_dir,
        train_json=train_json,
        test_json=test_json,
        overwrite=args.overwrite,
        sample_n=args.sample_n,
    )


if __name__ == "__main__":
    main()
