#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_staged_transformer_full_sweep.py

Gros sweep contrôlé pour tester :
  1. LR encoder ;
  2. LR head ;
  3. freeze/staged training ;
  4. taille modérée de la branche metadata/head ;
  5. différences Twitter-XLM-R vs CamemBERT-base.

Ce script est complémentaire de :
  run_camembert_large_tuned_experiments.py

À mettre dans le même dossier que :
  run_y_experiments.py
  run_base_2.py
  data/

Commande :
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python run_staged_transformer_full_sweep.py \
    --data-dir data \
    --output-dir outputs_staged_transformer_full_sweep \
    --num-workers 2 \
    --train-mode split \
    --local-files-only \
    --continue-on-error

Remarque :
  Le script génère beaucoup de runs. Il est fait pour tourner longtemps.
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Import du pipeline Y actuel :
# - run_base_2 via yexp.base ;
# - patch metadata V2 : v2_no_source, etc.
import run_y_experiments as yexp

base = yexp.base


# ============================================================
# HF loading patch
# ============================================================

_OriginalClassifier = getattr(yexp, "_OriginalTweetRoleClassifier", base.TweetRoleClassifier)


class FullSweepTweetRoleClassifier(_OriginalClassifier):
    def __init__(self, *args, **kwargs):
        if "model_name" in kwargs:
            model_name = kwargs["model_name"]
        elif len(args) >= 1:
            model_name = args[0]
        else:
            model_name = ""

        name = str(model_name).lower()
        if "camembert" in name:
            # Autodetect .bin/.safetensors depending on local cache.
            kwargs["use_safetensors"] = None
            print("[HF load] CamemBERT detected -> use_safetensors=None/autodetect")
        else:
            # Keep the robust behavior used for Twitter-XLM-R.
            kwargs["use_safetensors"] = False
            print("[HF load] non-CamemBERT -> use_safetensors=False")

        super().__init__(*args, **kwargs)


base.TweetRoleClassifier = FullSweepTweetRoleClassifier


# ============================================================
# Helpers
# ============================================================

def fmt_lr(x: float) -> str:
    # 5e-06 -> 5e6, 0.0005 -> 5e4
    s = f"{x:.0e}"
    s = s.replace("e-0", "e").replace("e-", "e")
    return s


def freeze_epochs_to_total_epochs(freeze_epochs: int, *, default_no_freeze: int = 3) -> int:
    # freeze=0 : on garde la comparaison standard 3 epochs.
    # freeze=1/2 : on ajoute une epoch pour laisser du temps après dégel.
    if freeze_epochs <= 0:
        return default_no_freeze
    return 4


def add_y11_like_runs(
    runs,
    *,
    prefix: str,
    model_name: str,
    batch_size: int = 16,
    eval_batch_size: int = 32,
):
    """
    Sweep complet Y11-like :
      - pair_variant empty
      - metadata v2_no_source
      - CLS
      - max_len 256
      - head simple
    """
    lr_encoders = [1e-5, 5e-6, 2e-6]
    lr_heads = [1e-3, 5e-4, 2e-4]
    freezes = [0, 1, 2]

    for lr_encoder in lr_encoders:
        for lr_head in lr_heads:
            for freeze in freezes:
                run_id = (
                    f"{prefix}_Y11_lr{fmt_lr(lr_encoder)}"
                    f"_head{fmt_lr(lr_head)}"
                    f"_freeze{freeze}"
                )
                runs.append(
                    base.RunConfig(
                        run_id,
                        model_name=model_name,
                        pair_variant="empty",
                        metadata_mode="v2_no_source",
                        pooling="cls",
                        max_len=256,
                        batch_size=batch_size,
                        eval_batch_size=eval_batch_size,
                        lr_encoder=lr_encoder,
                        lr_head=lr_head,
                        dropout=0.20,
                        meta_hidden=64,
                        hidden_head=256,
                        freeze_encoder_epochs=freeze,
                        epochs=freeze_epochs_to_total_epochs(freeze),
                        seed=42,
                    )
                )


def add_y11_balanced_head_runs(
    runs,
    *,
    prefix: str,
    model_name: str,
    batch_size: int = 16,
    eval_batch_size: int = 32,
):
    """
    Quelques variantes où on augmente un peu la branche metadata/head,
    sans aller jusqu'au Y26 complet.
    """
    configs = [
        # lr_encoder, lr_head, freeze, meta_hidden, hidden_head, dropout
        (5e-6, 5e-4, 1, 128, 512, 0.25),
        (5e-6, 5e-4, 2, 128, 512, 0.25),
        (2e-6, 5e-4, 1, 128, 512, 0.25),
        (5e-6, 2e-4, 1, 128, 512, 0.25),
        (5e-6, 5e-4, 1, 256, 512, 0.30),
        (5e-6, 2e-4, 1, 256, 512, 0.30),
    ]

    for lr_encoder, lr_head, freeze, meta_hidden, hidden_head, dropout in configs:
        run_id = (
            f"{prefix}_Y11bal_meta{meta_hidden}_head{hidden_head}"
            f"_lr{fmt_lr(lr_encoder)}_headlr{fmt_lr(lr_head)}_freeze{freeze}"
        )
        runs.append(
            base.RunConfig(
                run_id,
                model_name=model_name,
                pair_variant="empty",
                metadata_mode="v2_no_source",
                pooling="cls",
                max_len=256,
                batch_size=batch_size,
                eval_batch_size=eval_batch_size,
                lr_encoder=lr_encoder,
                lr_head=lr_head,
                dropout=dropout,
                meta_hidden=meta_hidden,
                hidden_head=hidden_head,
                freeze_encoder_epochs=freeze,
                epochs=4,
                seed=42,
            )
        )


def add_y26_like_runs(
    runs,
    *,
    prefix: str,
    model_name: str,
    batch_size: int = 16,
    eval_batch_size: int = 32,
):
    """
    Sweep Y26-like :
      - grosse branche metadata ;
      - meta_depth=2, classifier_depth=2 ;
      - dropout 0.30 ;
      - focus sur LR/freeze, pas sur toutes les tailles.
    """
    lr_encoders = [1e-5, 5e-6, 2e-6]
    lr_heads = [5e-4, 2e-4]
    freezes = [1, 2]

    for lr_encoder in lr_encoders:
        for lr_head in lr_heads:
            for freeze in freezes:
                run_id = (
                    f"{prefix}_Y26_lr{fmt_lr(lr_encoder)}"
                    f"_head{fmt_lr(lr_head)}"
                    f"_freeze{freeze}"
                )
                runs.append(
                    base.RunConfig(
                        run_id,
                        model_name=model_name,
                        pair_variant="empty",
                        metadata_mode="v2_no_source",
                        pooling="cls",
                        max_len=256,
                        batch_size=batch_size,
                        eval_batch_size=eval_batch_size,
                        lr_encoder=lr_encoder,
                        lr_head=lr_head,
                        dropout=0.30,
                        meta_hidden=256,
                        hidden_head=512,
                        meta_depth=2,
                        classifier_depth=2,
                        fusion_type="concat",
                        gate_hidden=128,
                        freeze_encoder_epochs=freeze,
                        epochs=4,
                        seed=42,
                    )
                )


def add_y26_lite_runs(
    runs,
    *,
    prefix: str,
    model_name: str,
    batch_size: int = 16,
    eval_batch_size: int = 32,
):
    """
    Variantes intermédiaires entre Y11 et Y26.
    Objectif :
      voir si Y26 était trop gros ou si la dynamique staged aide vraiment.
    """
    configs = [
        # lr_encoder, lr_head, freeze, meta_hidden, hidden_head, dropout
        (5e-6, 5e-4, 1, 128, 512, 0.25),
        (5e-6, 5e-4, 2, 128, 512, 0.25),
        (2e-6, 5e-4, 1, 128, 512, 0.25),
        (5e-6, 2e-4, 1, 128, 512, 0.25),
        (5e-6, 5e-4, 1, 256, 512, 0.30),
        (2e-6, 5e-4, 1, 256, 512, 0.30),
    ]

    for lr_encoder, lr_head, freeze, meta_hidden, hidden_head, dropout in configs:
        run_id = (
            f"{prefix}_Y26lite_meta{meta_hidden}_head{hidden_head}"
            f"_lr{fmt_lr(lr_encoder)}_headlr{fmt_lr(lr_head)}_freeze{freeze}"
        )
        runs.append(
            base.RunConfig(
                run_id,
                model_name=model_name,
                pair_variant="empty",
                metadata_mode="v2_no_source",
                pooling="cls",
                max_len=256,
                batch_size=batch_size,
                eval_batch_size=eval_batch_size,
                lr_encoder=lr_encoder,
                lr_head=lr_head,
                dropout=dropout,
                meta_hidden=meta_hidden,
                hidden_head=hidden_head,
                meta_depth=2,
                classifier_depth=2,
                fusion_type="concat",
                gate_hidden=128,
                freeze_encoder_epochs=freeze,
                epochs=4,
                seed=42,
            )
        )


# ============================================================
# Run list
# ============================================================

def get_staged_full_sweep_runs():
    txlmr = "cardiffnlp/twitter-xlm-roberta-base"
    cam = "camembert-base"

    runs = []

    # Twitter-XLM-R : Y11-like complet + Y26/Y26lite complet.
    add_y11_like_runs(runs, prefix="SWEEP_TXMLR", model_name=txlmr)
    add_y11_balanced_head_runs(runs, prefix="SWEEP_TXMLR", model_name=txlmr)
    add_y26_like_runs(runs, prefix="SWEEP_TXMLR", model_name=txlmr)
    add_y26_lite_runs(runs, prefix="SWEEP_TXMLR", model_name=txlmr)

    # CamemBERT-base : Y11-like complet + variantes équilibrées.
    # On ne met pas tout le Y26 complet en priorité pour CamemBERT-base,
    # mais on met quand même Y26lite pour tester l'équilibre metadata.
    add_y11_like_runs(runs, prefix="SWEEP_CAM", model_name=cam)
    add_y11_balanced_head_runs(runs, prefix="SWEEP_CAM", model_name=cam)
    add_y26_lite_runs(runs, prefix="SWEEP_CAM", model_name=cam)

    print(f"[full sweep] configured runs: {len(runs)}")
    return runs


base.get_default_runs = get_staged_full_sweep_runs


if __name__ == "__main__":
    base.main()
