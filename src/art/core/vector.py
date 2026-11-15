from __future__ import annotations

from typing import Sequence, Union

import numpy as np

ArrayLike = Union[Sequence[float], np.ndarray]


def as_vector(x: ArrayLike, name: str = "vector") -> np.ndarray:
    """Convert input to a 1-D float numpy array and validate it."""
    v = np.array(x, dtype=float, copy=True)
    if v.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got {v.ndim} dimensions")
    if v.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must contain only finite values")
    return v


def validate_unit_range(v: np.ndarray, name: str = "vector") -> np.ndarray:
    """Ensure every component lies in [0, 1]."""
    if np.any(v < 0.0) or np.any(v > 1.0):
        raise ValueError(f"{name} components must lie in the range [0, 1]")
    return v


def validate_same_shape(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")


def l1_norm(v: np.ndarray) -> float:
    """L1 norm |v| = sum(|v_i|)."""
    return float(np.sum(np.abs(v)))


def copy_vector(v: np.ndarray) -> np.ndarray:
    return np.array(v, dtype=float, copy=True)
