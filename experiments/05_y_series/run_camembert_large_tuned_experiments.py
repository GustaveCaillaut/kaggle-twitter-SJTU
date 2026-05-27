#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_camembert_large_tuned_experiments.py

Objectif :
    Tester CamemBERT-large avec les corrections discutées :
      - LR encoder plus prudent ;
      - LR head plus bas ;
      - freeze/staged training plus long ;
      - branche metadata plus large ;
      - batch effectif 16 via --grad-accum-steps 2.

À mettre dans le même dossier que :
    run_y_experiments.py
    run_base_2.py
    data/

Modèle Hugging Face :
    almanach/camembert-large

Commande conseillée :
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python run_camembert_large_tuned_experiments.py \
      --data-dir data \
      --output-dir outputs_camembert_large_tuned \
      --num-workers 2 \
      --train-mode split \
      --local-files-only \
      --continue-on-error \
      --grad-accum-steps 2

Important :
    batch_size=8 + --grad-accum-steps 2 simule un batch effectif de 16,
    comme les anciens runs Y/CAM base, tout en restant raisonnable en mémoire.
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import run_y_experiments as yexp

base = yexp.base


_OriginalClassifier = getattr(yexp, "_OriginalTweetRoleClassifier", base.TweetRoleClassifier)


class CamembertAwareTweetRoleClassifier(_OriginalClassifier):
    def __init__(self, *args, **kwargs):
        if "model_name" in kwargs:
            model_name = kwargs["model_name"]
        elif len(args) >= 1:
            model_name = args[0]
        else:
            model_name = ""

        if "camembert" in str(model_name).lower():
            kwargs["use_safetensors"] = None
            print("[HF load] CamemBERT detected -> use_safetensors=None/autodetect")
        else:
            kwargs["use_safetensors"] = False
            print("[HF load] non-CamemBERT -> use_safetensors=False")

        super().__init__(*args, **kwargs)


base.TweetRoleClassifier = CamembertAwareTweetRoleClassifier


def get_camembert_large_tuned_runs():
    caml = "almanach/camembert-large"

    return [
        base.RunConfig(
            "CAML_Y11_lr5e6_head5e4",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=5e-6,
            lr_head=5e-4,
            dropout=0.20,
            meta_hidden=64,
            hidden_head=256,
            freeze_encoder_epochs=0,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            "CAML_Y11_lr2e6_head5e4",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=2e-6,
            lr_head=5e-4,
            dropout=0.20,
            meta_hidden=64,
            hidden_head=256,
            freeze_encoder_epochs=0,
            epochs=3,
            seed=42,
        ),

        base.RunConfig(
            "CAML_Y11_freeze1_lr5e6_head5e4",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=5e-6,
            lr_head=5e-4,
            dropout=0.20,
            meta_hidden=64,
            hidden_head=256,
            freeze_encoder_epochs=1,
            epochs=4,
            seed=42,
        ),

        base.RunConfig(
            "CAML_Y11_freeze2_lr5e6_head5e4",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=5e-6,
            lr_head=5e-4,
            dropout=0.20,
            meta_hidden=64,
            hidden_head=256,
            freeze_encoder_epochs=2,
            epochs=4,
            seed=42,
        ),

        base.RunConfig(
            "CAML_Y11_freeze1_lr2e6_head5e4",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=2e-6,
            lr_head=5e-4,
            dropout=0.20,
            meta_hidden=64,
            hidden_head=256,
            freeze_encoder_epochs=1,
            epochs=4,
            seed=42,
        ),

        base.RunConfig(
            "CAML_Y11_meta128_head512_freeze1_lr5e6_head5e4",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=5e-6,
            lr_head=5e-4,
            dropout=0.25,
            meta_hidden=128,
            hidden_head=512,
            freeze_encoder_epochs=1,
            epochs=4,
            seed=42,
        ),

        base.RunConfig(
            "CAML_Y11_meta128_head512_freeze2_lr5e6_head5e4",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=5e-6,
            lr_head=5e-4,
            dropout=0.25,
            meta_hidden=128,
            hidden_head=512,
            freeze_encoder_epochs=2,
            epochs=4,
            seed=42,
        ),

        base.RunConfig(
            "CAML_Y26lite_freeze1_lr5e6_head5e4",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=5e-6,
            lr_head=5e-4,
            dropout=0.30,
            meta_hidden=256,
            hidden_head=512,
            meta_depth=2,
            classifier_depth=2,
            fusion_type="concat",
            gate_hidden=128,
            freeze_encoder_epochs=1,
            epochs=4,
            seed=42,
        ),
    ]


base.get_default_runs = get_camembert_large_tuned_runs


if __name__ == "__main__":
    base.main()
