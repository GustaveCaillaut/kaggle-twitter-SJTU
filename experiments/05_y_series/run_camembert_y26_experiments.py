#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_camembert_y26_experiments.py

Objectif :
    Tester proprement CamemBERT "toutes choses égales par ailleurs"
    contre les meilleures variantes Twitter-XLM-Roberta de la famille Y.

À mettre dans le même dossier que :
    run_y_experiments.py
    run_base.py ou run_base_2.py selon ton setup actuel

Lancement conseillé :
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python run_camembert_y26_experiments.py \
      --data-dir data \
      --output-dir outputs_camembert_y26 \
      --num-workers 2 \
      --train-mode split \
      --local-files-only \
      --continue-on-error

Pour lancer seulement le test principal :
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python run_camembert_y26_experiments.py \
      --data-dir data \
      --output-dir outputs_camembert_y26 \
      --num-workers 2 \
      --train-mode split \
      --local-files-only \
      --continue-on-error \
      --only-run CAM_Y26_like_freeze1_bigfusion
"""

from __future__ import annotations

# Import important :
# - récupère les metadata V2 : v2_no_source, etc.
# - récupère le run_base actuellement utilisé par run_y_experiments.
import run_y_experiments as yexp

base = yexp.base


# ============================================================
# HF loading patch
# ============================================================
# Dans nos runs XLM-R, on forçait use_safetensors=False pour éviter
# les problèmes de conversion HF en local/offline.
#
# Pour CamemBERT, selon le cache local, il peut au contraire n'y avoir
# que model.safetensors. On force donc use_safetensors=True uniquement
# pour les modèles dont le nom contient "camembert".
# ============================================================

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
            kwargs["use_safetensors"] = True
            print("[HF load] CamemBERT detected -> use_safetensors=True")
        else:
            kwargs["use_safetensors"] = False
            print("[HF load] non-CamemBERT -> use_safetensors=False")

        super().__init__(*args, **kwargs)


base.TweetRoleClassifier = CamembertAwareTweetRoleClassifier


# ============================================================
# CamemBERT controlled experiments
# ============================================================

def get_camembert_runs():
    cam = "camembert-base"

    return [
        # ------------------------------------------------------------
        # 1) Y11-like controlled comparison
        # ------------------------------------------------------------
        # Compare directly with:
        #   Y11_txlmr_v2_no_source_l256
        #
        # Same:
        #   pair_variant empty
        #   metadata_mode v2_no_source
        #   pooling cls
        #   max_len 256
        #   simple metadata/head
        #   no freeze
        #
        # Only changed:
        #   model_name = camembert-base
        base.RunConfig(
            "CAM_Y11_like_v2_no_source_l256",
            model_name=cam,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=16,
            eval_batch_size=32,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            meta_hidden=64,
            hidden_head=256,
            freeze_encoder_epochs=0,
            epochs=3,
            seed=42,
        ),

        # ------------------------------------------------------------
        # 2) Y26-like controlled comparison: main test
        # ------------------------------------------------------------
        # Compare directly with:
        #   Y26_y11_freeze1_bigfusion / Y261-like config
        #
        # Same:
        #   v2_no_source
        #   empty pair
        #   cls
        #   L256
        #   freeze 1 epoch
        #   big metadata branch
        #   big classifier head
        #   dropout 0.30
        #
        # Only changed:
        #   model_name = camembert-base
        base.RunConfig(
            "CAM_Y26_like_freeze1_bigfusion",
            model_name=cam,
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
            fusion_type="concat",
            gate_hidden=128,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=42,
        ),

        # ------------------------------------------------------------
        # 3) Same Y26-like CamemBERT with seed 12
        # ------------------------------------------------------------
        # This is useful if the seed 42 result is promising.
        # It also matches the later Y261_seed12 philosophy.
        base.RunConfig(
            "CAM_Y26_like_freeze1_bigfusion_seed12",
            model_name=cam,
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
            fusion_type="concat",
            gate_hidden=128,
            freeze_encoder_epochs=1,
            epochs=3,
            seed=12,
        ),
    ]


base.get_default_runs = get_camembert_runs


if __name__ == "__main__":
    base.main()
