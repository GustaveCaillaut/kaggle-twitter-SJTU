# -*- coding: utf-8 -*-
"""Wrapper for C15: MLP user-level + SVD100 text representation."""

from src.common_runner import train_classical_model

MODEL_KEY = "c15"


def train(args):
    train_classical_model(MODEL_KEY, args)
