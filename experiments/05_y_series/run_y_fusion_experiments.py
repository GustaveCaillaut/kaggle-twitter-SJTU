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
        # ============================================================
        # A — Bigger fusion autour de Y11
        # ============================================================

        base.RunConfig(
            "Y20_y11_bigfusion",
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
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            "Y21_y11_bigfusion_drop035",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=8e-6,
            lr_head=5e-4,
            dropout=0.35,
            meta_hidden=256,
            hidden_head=512,
            meta_depth=2,
            classifier_depth=2,
            epochs=3,
            seed=42,
        ),

        # ============================================================
        # B — Gated fusion
        # ============================================================

        base.RunConfig(
            "Y22_y11_gatedfusion",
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
            fusion_type="gated_concat",
            gate_hidden=256,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            "Y23_y11_gatedfusion_freeze1",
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
            fusion_type="gated_concat",
            gate_hidden=256,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=42,
        ),

        # ============================================================
        # C — Y11 + philosophie X13/Y17 : freeze / régularisation
        # ============================================================

        base.RunConfig(
            "Y24_y11_freeze1",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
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
            "Y25_y11_freeze1_drop03",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=7e-4,
            dropout=0.30,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            "Y26_y11_freeze1_bigfusion",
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
            seed=42,
        ),

        # ============================================================
        # D — Ablations avec grosse fusion
        # ============================================================

        base.RunConfig(
            "Y27_y12_no_ratios_bigfusion",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_ratios",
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
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            "Y28_y14_noquoted_bigfusion",
            model_name=txlmr,
            pair_variant="empty",
            metadata_mode="v2_no_quoted",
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
            epochs=3,
            seed=42,
        ),
    ]


# On remplace la liste de runs de run_y_experiments par seulement Y20-Y28.
base.get_default_runs = get_y_fusion_runs


if __name__ == "__main__":
    base.main()


