"""Selfish Herd Optimizer (SHO) hyperparameter search, an alternative to the evolutionary Tuner in engine/tuner.py."""

from .sho import sho

__all__ = ["sho"]