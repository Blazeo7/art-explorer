"""Squashing of unbounded inputs into (0, 1) for algorithms that need the unit hypercube."""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def sigmoid(x: np.ndarray, center: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """σ(x) = 1 / (1 + exp(-(x - c) / s)), applied element-wise. Maps all reals into (0, 1)."""
    z = (np.asarray(x, dtype=float) - center) / scale
    return 0.5 * (1.0 + np.tanh(0.5 * z))  # numerically stable form of the logistic function


def logit(p: np.ndarray, center: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """Inverse of sigmoid: c + s · ln(p / (1 - p)). p is clipped away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return center + scale * np.log(p / (1.0 - p))
