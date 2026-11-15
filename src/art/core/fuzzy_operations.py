from __future__ import annotations

import numpy as np

from art.core.vector import validate_same_shape


def fuzzy_and(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fuzzy AND: component-wise minimum."""
    validate_same_shape(a, b)
    return np.minimum(a, b)


def fuzzy_or(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fuzzy OR: component-wise maximum."""
    validate_same_shape(a, b)
    return np.maximum(a, b)
