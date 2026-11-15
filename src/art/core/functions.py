from __future__ import annotations

import numpy as np

from art.core.fuzzy_operations import fuzzy_and
from art.core.vector import l1_norm


def choice_function(input_vector: np.ndarray, weight: np.ndarray, alpha: float) -> float:
    """T_j = |I ^ w_j| / (alpha + |w_j|)."""
    return l1_norm(fuzzy_and(input_vector, weight)) / (alpha + l1_norm(weight))


def match_function(input_vector: np.ndarray, weight: np.ndarray) -> float:
    """M_j = |I ^ w_j| / |I|."""
    norm_input = l1_norm(input_vector)
    if norm_input == 0.0:
        return 1.0
    return l1_norm(fuzzy_and(input_vector, weight)) / norm_input


def weight_update(input_vector: np.ndarray, weight: np.ndarray, beta: float) -> np.ndarray:
    """w_new = beta * (I ^ w) + (1 - beta) * w."""
    return beta * fuzzy_and(input_vector, weight) + (1.0 - beta) * weight
