#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_tabular_metadata_experiments.py

Metadata-only experiments for the Twitter role Kaggle task.

Launch:
    python run_tabular_metadata_experiments.py \
      --data-dir data \
      --output-dir outputs_tabular \
      --continue-on-error

Recommended installs:
    pip install catboost lightgbm

If LightGBM is not installed, LightGBM runs will fail/skip depending on --continue-on-error.
CatBoost is the priority.
"""

from __future__ import annotations

import argparse

from tabular_experiment_base import TabularRunConfig, run_tabular_experiments


def get_runs():
    return [
        # ------------------------------------------------------------
        # Logistic baselines
        # ------------------------------------------------------------
        TabularRunConfig(
            run_id="TAB_LR_v2_no_source",
            feature_mode="v2_no_source",
            model_type="logreg",
            seed=42,
            params={
                "C": 1.0,
                "solver": "saga",
                "max_iter": 5000,
                "class_weight": "balanced",
            },
        ),

        TabularRunConfig(
            run_id="TAB_LR_v3_safe",
            feature_mode="v3_safe",
            model_type="logreg",
            seed=42,
            params={
                "C": 1.0,
                "solver": "saga",
                "max_iter": 5000,
                "class_weight": "balanced",
            },
        ),

        # ------------------------------------------------------------
        # CatBoost V2
        # ------------------------------------------------------------
        TabularRunConfig(
            run_id="TAB_CB_v2_no_source_depth6",
            feature_mode="v2_no_source",
            model_type="catboost",
            seed=42,
            params={
                "iterations": 3000,
                "depth": 6,
                "learning_rate": 0.03,
                "l2_leaf_reg": 4.0,
                "random_strength": 1.0,
                "early_stopping_rounds": 200,
                "verbose": 100,
            },
        ),

        TabularRunConfig(
            run_id="TAB_CB_v2_full_depth6",
            feature_mode="v2_full",
            model_type="catboost",
            seed=42,
            params={
                "iterations": 3000,
                "depth": 6,
                "learning_rate": 0.03,
                "l2_leaf_reg": 4.0,
                "random_strength": 1.0,
                "early_stopping_rounds": 200,
                "verbose": 100,
            },
        ),

        # ------------------------------------------------------------
        # CatBoost V3 safe
        # ------------------------------------------------------------
        TabularRunConfig(
            run_id="TAB_CB_v3_safe_depth4",
            feature_mode="v3_safe",
            model_type="catboost",
            seed=42,
            params={
                "iterations": 4000,
                "depth": 4,
                "learning_rate": 0.035,
                "l2_leaf_reg": 5.0,
                "random_strength": 1.0,
                "early_stopping_rounds": 250,
                "verbose": 100,
            },
        ),

        TabularRunConfig(
            run_id="TAB_CB_v3_safe_depth6",
            feature_mode="v3_safe",
            model_type="catboost",
            seed=42,
            params={
                "iterations": 4000,
                "depth": 6,
                "learning_rate": 0.03,
                "l2_leaf_reg": 5.0,
                "random_strength": 1.0,
                "early_stopping_rounds": 250,
                "verbose": 100,
            },
        ),

        TabularRunConfig(
            run_id="TAB_CB_v3_safe_depth8_reg",
            feature_mode="v3_safe",
            model_type="catboost",
            seed=42,
            params={
                "iterations": 4000,
                "depth": 8,
                "learning_rate": 0.025,
                "l2_leaf_reg": 8.0,
                "random_strength": 1.5,
                "early_stopping_rounds": 250,
                "verbose": 100,
            },
        ),

        TabularRunConfig(
            run_id="TAB_CB_v3_safe_no_source_depth6",
            feature_mode="v3_safe_no_source",
            model_type="catboost",
            seed=42,
            params={
                "iterations": 4000,
                "depth": 6,
                "learning_rate": 0.03,
                "l2_leaf_reg": 5.0,
                "random_strength": 1.0,
                "early_stopping_rounds": 250,
                "verbose": 100,
            },
        ),

        # ------------------------------------------------------------
        # CatBoost V3 aggressive
        # ------------------------------------------------------------
        TabularRunConfig(
            run_id="TAB_CB_v3_aggressive_depth4",
            feature_mode="v3_aggressive",
            model_type="catboost",
            seed=42,
            params={
                "iterations": 4000,
                "depth": 4,
                "learning_rate": 0.035,
                "l2_leaf_reg": 6.0,
                "random_strength": 1.5,
                "early_stopping_rounds": 250,
                "verbose": 100,
            },
        ),

        TabularRunConfig(
            run_id="TAB_CB_v3_aggressive_depth6",
            feature_mode="v3_aggressive",
            model_type="catboost",
            seed=42,
            params={
                "iterations": 4000,
                "depth": 6,
                "learning_rate": 0.03,
                "l2_leaf_reg": 8.0,
                "random_strength": 2.0,
                "early_stopping_rounds": 250,
                "verbose": 100,
            },
        ),

        # ------------------------------------------------------------
        # CatBoost seed diversity, useful if one config works
        # ------------------------------------------------------------
        TabularRunConfig(
            run_id="TAB_CB_v3_safe_depth6_seed12",
            feature_mode="v3_safe",
            model_type="catboost",
            seed=12,
            params={
                "iterations": 4000,
                "depth": 6,
                "learning_rate": 0.03,
                "l2_leaf_reg": 5.0,
                "random_strength": 1.0,
                "early_stopping_rounds": 250,
                "verbose": 100,
            },
        ),

        # ------------------------------------------------------------
        # LightGBM V3, optional diversity
        # ------------------------------------------------------------
        TabularRunConfig(
            run_id="TAB_LGBM_v3_safe",
            feature_mode="v3_safe",
            model_type="lightgbm",
            seed=42,
            params={
                "n_estimators": 3000,
                "learning_rate": 0.025,
                "num_leaves": 31,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 2.0,
                "reg_alpha": 0.0,
                "early_stopping_rounds": 150,
                "verbose": 100,
            },
        ),

        TabularRunConfig(
            run_id="TAB_LGBM_v3_aggressive",
            feature_mode="v3_aggressive",
            model_type="lightgbm",
            seed=42,
            params={
                "n_estimators": 3000,
                "learning_rate": 0.025,
                "num_leaves": 31,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 3.0,
                "reg_alpha": 0.0,
                "early_stopping_rounds": 150,
                "verbose": 100,
            },
        ),
    ]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--x-train", type=str, default=None)
    p.add_argument("--y-train", type=str, default=None)
    p.add_argument("--x-test", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="outputs_tabular")
    p.add_argument("--only-run", nargs="*", default=None)
    p.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force-features", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    run_tabular_experiments(
        runs=get_runs(),
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        x_train=args.x_train,
        y_train=args.y_train,
        x_test=args.x_test,
        only_run=args.only_run,
        continue_on_error=args.continue_on_error,
        force_features=args.force_features,
    )


if __name__ == "__main__":
    main()
