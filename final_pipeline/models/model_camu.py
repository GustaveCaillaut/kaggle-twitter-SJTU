# -*- coding: utf-8 -*-
"""Wrapper for the CAMU model: CamemBERT user-level Y11BAL, max length 256."""

from src.common_runner import train_transformer_model

MODEL_KEY = "camu"


def train(args):
    train_transformer_model(MODEL_KEY, args)
