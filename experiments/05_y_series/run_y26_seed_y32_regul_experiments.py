#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_y_fusion_experiments.py

Nouvelle vague Y20-Y28 : expériences de fusion autour de la meilleure base Y11.

À lancer directement, sans script .sh :

    python run_y_fusion_experiments.py \
      --data-dir data \
      --output-dir outputs_y_fusion \
      --num-workers 2 \
      --train-mode split \
      --local-files-only \
      --continue-on-error

Important :
- Ce fichier importe run_y_experiments pour récupérer :
    1) le patch use_safetensors=False ;
    2) les metadata modes V2 : v2_no_source, v2_no_ratios, v2_no_quoted, etc.
- Il suppose que run_y_experiments importe le bon run_base/run_base_2 déjà modifié
  avec les nouveaux paramètres de fusion :
    meta_depth, classifier_depth, fusion_type, gate_hidden.
"""

from __future__ import annotations

import run_y_experiments as yexp

# yexp.base est le module run_base déjà patché par run_y_experiments :
# - RobustTweetRoleClassifier
# - build_metadata_features_patched avec V2
base = yexp.base


def get_y_fusion_runs():
    txlmr = "cardiffnlp/twitter-xlm-roberta-base"

    return [
        base.RunConfig(
            "Y35_y32_meta_depth3_drop035",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=8e-6,
            lr_head=3e-4,
            dropout=0.35,
            meta_hidden=256,
            hidden_head=512,
            meta_depth=3,
            classifier_depth=2,
            freeze_encoder_epochs=1,
            epochs=5,
            seed=42,
        ),

        base.RunConfig(
            "Y36_y32_meta_depth3_drop04",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=8e-6,
            lr_head=3e-4,
            dropout=0.40,
            meta_hidden=256,
            hidden_head=512,
            meta_depth=3,
            classifier_depth=2,
            freeze_encoder_epochs=1,
            epochs=5,
            seed=42,
        ),

        base.RunConfig(
            "Y37_y32_meta_depth3_smaller_meta",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=4e-4,
            dropout=0.30,
            meta_hidden=192,
            hidden_head=512,
            meta_depth=3,
            classifier_depth=2,
            freeze_encoder_epochs=1,
            epochs=5,
            seed=42,
        ),

        base.RunConfig(
            "Y261_seed12",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=5e-4,
            dropout=0.30,
            meta_hidden=256,
            hidden_head=512,
            meta_depth=2,
            classifier_depth=2,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=12,
        ),

        base.RunConfig(
            "Y262_seed23",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=5e-4,
            dropout=0.30,
            meta_hidden=256,
            hidden_head=512,
            meta_depth=2,
            classifier_depth=2,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=23,
        ),

        base.RunConfig(
            "Y263_seed34",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=5e-4,
            dropout=0.30,
            meta_hidden=256,
            hidden_head=512,
            meta_depth=2,
            classifier_depth=2,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=34,
        ),

        base.RunConfig(
            "Y264_seed46",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=5e-4,
            dropout=0.30,
            meta_hidden=256,
            hidden_head=512,
            meta_depth=2,
            classifier_depth=2,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=46,
        )

        
    ]


# On remplace la liste de runs de run_y_experiments par seulement Y20-Y28.
base.get_default_runs = get_y_fusion_runs


if __name__ == "__main__":
    base.main()


