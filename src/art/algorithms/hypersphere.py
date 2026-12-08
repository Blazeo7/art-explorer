from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from art.algorithms.search import SearchART, SearchState
from art.core.hypersphere import hypersphere_update


@dataclass(frozen=True)
class HypersphereARTParameters:
    alpha: float = 0.001  # choice parameter, > 0
    beta: float = 1.0     # learning rate, in (0, 1]
    rho: float = 0.75     # vigilance, in [0, 1]
    # Radial extent R̄, at least half the largest distance between inputs.
    # None = half the diagonal of the unit hypercube, sqrt(M) / 2.
    r_bar: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.alpha > 0.0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if not 0.0 < self.beta <= 1.0:
            raise ValueError(f"beta must be in (0, 1], got {self.beta}")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {self.rho}")
        if self.r_bar is not None and not self.r_bar > 0.0:
            raise ValueError(f"r_bar must be > 0, got {self.r_bar}")

    def radial_extent(self, n_dims: int) -> float:
        """R̄ for inputs of `n_dims` dimensions."""
        return self.r_bar if self.r_bar is not None else float(n_dims) ** 0.5 / 2.0


@dataclass
class Hypersphere:
    """Hypersphere ART category: centre m and radius R."""

    id: int
    center: np.ndarray
    radius: float = 0.0
    cluster: Optional[int] = None
    label: Optional[int] = None

    def __post_init__(self) -> None:
        self.center = np.array(self.center, dtype=float, copy=True)
        self.radius = float(self.radius)


@dataclass
class HypersphereARTState(SearchState):
    """Categories are `Hypersphere`s on the raw input."""

    r_bar: Optional[float] = None  # radial extent in use, fixed by the first input


class HypersphereART(SearchART):
    """Hypersphere ART (Anagnostopoulos & Georgiopoulos, 2000).

    Same search as Fuzzy ART, but categories are hyperspheres in the raw input
    space; no complement coding is needed. With d_j = ||x - m_j|| and the
    radial extent R̄:

    * choice T_j = (R̄ - max(R_j, d_j)) / (R̄ - R_j + α)
    * match  M_j = 1 - max(R_j, d_j) / R̄
    * learning grows the sphere toward x (see `hypersphere_update`)
    * a new category is a radius-0 sphere at x.

    `categories` exposes each sphere as a `Category` whose weight is the centre
    followed by the radius: [m_1, ..., m_M, R].
    """

    parameters_class = HypersphereARTParameters
    state_class = HypersphereARTState

    def start_input(self, input_vector: Any, label: Optional[int] = None) -> None:
        super().start_input(input_vector, label)
        s = self._state
        if s.r_bar is None:
            s.r_bar = self._parameters.radial_extent(s.input.size)

    @property
    def spheres(self) -> List[Hypersphere]:
        return copy.deepcopy(self._state.categories)

    @property
    def radial_extent(self) -> Optional[float]:
        return self._state.r_bar

    # ------------------------------------------------------------------ hooks

    def _input_size(self, record: Hypersphere) -> int:
        return record.center.size

    def _reach(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """max(R_j, ||x - m_j||) for every input and sphere, and the radii R_j."""
        spheres = self._state.categories
        centers = np.stack([h.center for h in spheres])
        radii = np.array([h.radius for h in spheres])
        dist = np.linalg.norm(inputs[:, None, :] - centers[None, :, :], axis=2)
        return np.maximum(radii[None, :], dist), radii

    def _choices(self, inputs: np.ndarray) -> np.ndarray:
        reach, radii = self._reach(inputs)
        r_bar = self._state.r_bar
        return (r_bar - reach) / (r_bar - radii[None, :] + self._parameters.alpha)

    def _matches(self, inputs: np.ndarray) -> np.ndarray:
        reach, _ = self._reach(inputs)
        return 1.0 - reach / self._state.r_bar

    def _new_category(self, new_id: int, x: np.ndarray) -> Hypersphere:
        return Hypersphere(new_id, x, 0.0)

    def _creation_data(self, record: Hypersphere) -> Dict[str, Any]:
        return {"center": record.center.tolist(), "radius": record.radius}

    def _learn(self, record: Hypersphere, x: np.ndarray) -> Dict[str, Any]:
        beta = self._parameters.beta
        old_center, old_radius = record.center.copy(), record.radius
        record.center, record.radius = hypersphere_update(x, record.center, record.radius, beta)
        return {
            "old_center": old_center.tolist(),
            "old_radius": old_radius,
            "new_center": record.center.tolist(),
            "new_radius": record.radius,
            "beta": beta,
        }

    def _weight(self, record: Hypersphere) -> np.ndarray:
        return np.append(record.center, record.radius)
