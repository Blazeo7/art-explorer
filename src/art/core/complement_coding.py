from __future__ import annotations

import numpy as np

from art.core.vector import validate_unit_range


def complement_code(x: np.ndarray) -> np.ndarray:
    """Transform x (in [0, 1]^M) into I = (x, 1 - x) in [0, 1]^(2M)."""
    validate_unit_range(x)
    return np.concatenate([x, 1.0 - x])


def is_complement_coded(v: np.ndarray, atol: float = 1e-9) -> bool:
    """Check whether v has the form (x, 1 - x)."""
    if v.size % 2 != 0:
        return False
    half = v.size // 2
    return bool(np.allclose(v[:half] + v[half:], 1.0, atol=atol))
