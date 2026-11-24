"""Gaussian ART functions (Williamson, 1996).

A category is an axis-aligned Gaussian: mean μ, standard deviation σ per
dimension, and the number n of inputs it has learned.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def mahalanobis_sq(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Σ_i ((x_i - μ_i) / σ_i)^2 (squared distance in units of standard deviations)."""
    z = (np.asarray(x, dtype=float) - np.asarray(mean, dtype=float)) / np.asarray(std, dtype=float)
    return float(np.sum(z * z))


def gaussian_match(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """M_j = exp(-½ Σ ((x - μ_j) / σ_j)^2), the unnormalised likelihood. Vigilance passes when M_j >= rho."""
    return math.exp(-0.5 * mahalanobis_sq(x, mean, std))


def gaussian_choice(x: np.ndarray, mean: np.ndarray, std: np.ndarray, prior: float) -> float:
    """T_j = log p(x | j) + log P(j): Gaussian log-likelihood plus log prior (n_j / Σ n)."""
    std = np.asarray(std, dtype=float)
    m = std.size
    log_norm = float(np.sum(np.log(std))) + 0.5 * m * math.log(2.0 * math.pi)
    log_likelihood = -0.5 * mahalanobis_sq(x, mean, std) - log_norm
    return log_likelihood + math.log(prior)


def gaussian_update(
    x: np.ndarray, mean: np.ndarray, std: np.ndarray, count: int
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Incremental estimate of mean and standard deviation after learning x.

    n_new = n + 1
    μ_new = (1 - 1/n_new) μ + (1/n_new) x
    σ_new = sqrt((1 - 1/n_new) σ^2 + (1/n_new) (x - μ_new)^2)
    """
    x = np.asarray(x, dtype=float)
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    n = count + 1
    rate = 1.0 / n
    new_mean = (1.0 - rate) * mean + rate * x
    new_std = np.sqrt((1.0 - rate) * std ** 2 + rate * (x - new_mean) ** 2)
    return new_mean, new_std, n
