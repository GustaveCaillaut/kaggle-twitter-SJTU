#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import run_notebook_style_transformer_sweep as base


def get_priority_runs():
    txlmr = "cardiffnlp/twitter-xlm-roberta-base"

    return [
        # ============================================================
        # T1 family: best current idea
        # main tweet only, no auxiliary text
        # ============================================================

        base.RunConfig(
            run_id="X1_T1_noaux_l256",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=2e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X2_T1_noaux_l192_lr1e5",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="notebook",
            pooling="cls",
            max_len=192,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X3_T1_noaux_l256_lr1e5",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X4_T1_noaux_l256_lr1e5_seed123",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=123,
        ),

        base.RunConfig(
            run_id="X5_T1_noaux_l256_lr1e5_seed777",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=777,
        ),

        # ============================================================
        # T4 family: auxiliary text enriched with source/lang
        # T4 was also very strong
        # ============================================================

        base.RunConfig(
            run_id="X6_T4_bioquotedsource_l256",
            model_name=txlmr,
            pair_variant="bio_quoted_source",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=2e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X7_T4_bioquotedsource_l192_lr1e5",
            model_name=txlmr,
            pair_variant="bio_quoted_source",
            metadata_mode="notebook",
            pooling="cls",
            max_len=192,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X8_T4_bioquotedsource_l256_lr1e5",
            model_name=txlmr,
            pair_variant="bio_quoted_source",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X9_T4_bioquotedsource_l256_lr1e5_seed123",
            model_name=txlmr,
            pair_variant="bio_quoted_source",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=123,
        ),

        base.RunConfig(
            run_id="X10_T4_bioquotedsource_l256_lr1e5_seed777",
            model_name=txlmr,
            pair_variant="bio_quoted_source",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=777,
        ),

        # ============================================================
        # Regularization around best ideas
        # ============================================================

        base.RunConfig(
            run_id="X11_T1_noaux_l256_lr1e5_drop03",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.30,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X12_T4_bioquotedsource_l256_lr1e5_drop03",
            model_name=txlmr,
            pair_variant="bio_quoted_source",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.30,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X13_T1_noaux_l256_lr1e5_freeze1",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            run_id="X14_T4_bioquotedsource_l256_lr1e5_freeze1",
            model_name=txlmr,
            pair_variant="bio_quoted_source",
            metadata_mode="notebook",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=42,
        ),
    ]


base.get_default_runs = get_priority_runs

if __name__ == "__main__":
    base.main()
