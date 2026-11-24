from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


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
