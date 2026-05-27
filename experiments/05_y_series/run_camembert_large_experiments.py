#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_camembert_large_experiments.py

Objectif :
    Tester CamemBERT-large proprement dans notre pipeline Y.

À mettre dans le même dossier que :
    run_y_experiments.py
    run_base_2.py
    data/

Modèle Hugging Face :
    almanach/camembert-large

Runs lancés par défaut :
    CAML_TEXT_ONLY_l256_lr1e5
    CAML_Y11_like_v2_no_source_l256_lr1e5
    CAML_Y11_like_v2_no_source_l256_lr5e6

Commande conseillée :
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python run_camembert_large_experiments.py \
      --data-dir data \
      --output-dir outputs_camembert_large \
      --num-workers 2 \
      --train-mode split \
      --local-files-only \
      --continue-on-error

Pour lancer seulement le run principal :
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python run_camembert_large_experiments.py \
      --data-dir data \
      --output-dir outputs_camembert_large \
      --num-workers 2 \
      --train-mode split \
      --local-files-only \
      --continue-on-error \
      --only-run CAML_Y11_like_v2_no_source_l256_lr1e5
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# On importe run_y_experiments pour récupérer :
# - run_base_2 via yexp.base
# - les metadata V2 patchées : v2_no_source, etc.
# - la classe RunConfig récente avec meta_depth/classifier_depth/fusion_type
import run_y_experiments as yexp

base = yexp.base


# ============================================================
# HF loading patch
# ============================================================
# run_y_experiments force use_safetensors=False pour éviter les soucis
# avec Twitter-XLM-R et safetensors_conversion.
#
# Pour CamemBERT/CamemBERT-large, on veut au contraire laisser
# Transformers choisir automatiquement le format disponible dans le cache :
#   use_safetensors=None
#
# Ça évite :
# - de forcer .bin s'il n'existe pas ;
# - de forcer .safetensors s'il n'existe pas ;
# - tout en gardant le comportement robuste non-safetensors pour les autres modèles.
# ============================================================

_OriginalClassifier = getattr(yexp, "_OriginalTweetRoleClassifier", base.TweetRoleClassifier)


class CamembertLargeAwareTweetRoleClassifier(_OriginalClassifier):
    def __init__(self, *args, **kwargs):
        if "model_name" in kwargs:
            model_name = kwargs["model_name"]
        elif len(args) >= 1:
            model_name = args[0]
        else:
            model_name = ""

        model_name_lower = str(model_name).lower()

        if "camembert" in model_name_lower:
            kwargs["use_safetensors"] = None
            print("[HF load] CamemBERT detected -> use_safetensors=None/autodetect")
        else:
            kwargs["use_safetensors"] = False
            print("[HF load] non-CamemBERT -> use_safetensors=False")

        super().__init__(*args, **kwargs)


base.TweetRoleClassifier = CamembertLargeAwareTweetRoleClassifier


# ============================================================
# CamemBERT-large experiments
# ============================================================

def get_camembert_large_runs():
    caml = "almanach/camembert-large"

    return [
        # ------------------------------------------------------------
        # 1) Diagnostic pur : CamemBERT-large texte seul.
        # ------------------------------------------------------------
        # Compare avec :
        #   Y6_camembert_text_only_l256
        #   Y1_txlmr_text_only_l256
        #
        # Intérêt :
        #   savoir si le backbone large comprend mieux le tweet seul.
        base.RunConfig(
            "CAML_TEXT_ONLY_l256_lr1e5",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="none",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=1e-5,
            lr_head=1e-3,
            dropout=0.20,
            epochs=3,
            seed=42,
        ),

        # ------------------------------------------------------------
        # 2) Test principal : Y11-like avec CamemBERT-large.
        # ------------------------------------------------------------
        # Compare avec :
        #   Y11_txlmr_v2_no_source_l256
        #   CAM_Y11_like_v2_no_source_l256
        #
        # Même setup que Y11-like :
        #   - tweet seul côté Transformer
        #   - metadata v2_no_source
        #   - CLS
        #   - L256
        #   - head simple
        #   - pas de freeze
        #
        # Seul changement :
        #   camembert-large.
        base.RunConfig(
            "CAML_Y11_like_v2_no_source_l256_lr1e5",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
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
        # 3) Même chose mais LR encoder plus bas.
        # ------------------------------------------------------------
        # CamemBERT-large peut être plus fragile au fine-tuning.
        # Si lr=1e-5 bouge trop, lr=5e-6 peut mieux généraliser.
        base.RunConfig(
            "CAML_Y11_like_v2_no_source_l256_lr5e6",
            model_name=caml,
            pair_variant="empty",
            metadata_mode="v2_no_source",
            pooling="cls",
            max_len=256,
            batch_size=8,
            eval_batch_size=16,
            lr_encoder=5e-6,
            lr_head=1e-3,
            dropout=0.20,
            meta_hidden=64,
            hidden_head=256,
            freeze_encoder_epochs=0,
            epochs=3,
            seed=42,
        ),
    ]


base.get_default_runs = get_camembert_large_runs


if __name__ == "__main__":
    base.main()
