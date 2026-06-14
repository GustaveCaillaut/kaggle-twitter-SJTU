# -*- coding: utf-8 -*-
"""Wrapper for the TX26 model: Twitter-XLM-R user-level Y26, max length 256."""

from src.common_runner import train_transformer_model

MODEL_KEY = "tx26"


def train(args):
    train_transformer_model(MODEL_KEY, args)
