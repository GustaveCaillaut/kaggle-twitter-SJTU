# -*- coding: utf-8 -*-
"""Wrapper for C12: CatBoost user-level + stacked TF-IDF text probability."""

from src.common_runner import train_classical_model

MODEL_KEY = "c12"


def train(args):
    train_classical_model(MODEL_KEY, args)
