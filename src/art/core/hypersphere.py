"""Hypersphere ART functions (Anagnostopoulos & Georgiopoulos, 2000).

A category is a hypersphere with centre m and radius R inside a space whose
size is bounded by the radial extent R̄ (R̄ ≥ half the largest distance between
two inputs).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def distance(x: np.ndarray, center: np.ndarray) -> float:
    """Euclidean distance ||x - m||."""
    return float(np.linalg.norm(np.asarray(x, dtype=float) - np.asarray(center, dtype=float)))


def hypersphere_choice(x: np.ndarray, center: np.ndarray, radius: float, r_bar: float, alpha: float) -> float:
    """T_j = (R̄ - max(R_j, ||x - m_j||)) / (R̄ - R_j + alpha)."""
    return (r_bar - max(radius, distance(x, center))) / (r_bar - radius + alpha)


def hypersphere_match(x: np.ndarray, center: np.ndarray, radius: float, r_bar: float) -> float:
    """M_j = 1 - max(R_j, ||x - m_j||) / R̄. Vigilance passes when M_j >= rho."""
    return 1.0 - max(radius, distance(x, center)) / r_bar


def hypersphere_update(x: np.ndarray, center: np.ndarray, radius: float, beta: float) -> Tuple[np.ndarray, float]:
    """Move the sphere toward x and grow it.

    R_new = R + (beta / 2) * (max(R, d) - R)
    m_new = m + (beta / 2) * (x - m) * (1 - min(R, d) / d),   d = ||x - m||

    With beta = 1 the result is the smallest sphere containing the old sphere and x.
    """
    x = np.asarray(x, dtype=float)
    center = np.asarray(center, dtype=float)
    d = distance(x, center)
    new_radius = radius + beta / 2.0 * (max(radius, d) - radius)
    if d == 0.0:
        return center.copy(), new_radius
    new_center = center + beta / 2.0 * (x - center) * (1.0 - min(radius, d) / d)
    return new_center, new_radius
