# -*- coding: utf-8 -*-
"""Wrapper for the TX11 model: Twitter-XLM-R user-level Y11BAL, max length 256."""

from src.common_runner import train_transformer_model

MODEL_KEY = "tx11"


def train(args):
    train_transformer_model(MODEL_KEY, args)
