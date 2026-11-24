from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GaussianARTParameters:
    rho: float = 0.01    # vigilance, in [0, 1]; minimum unnormalised likelihood to accept
    gamma: float = 0.1   # initial standard deviation of a new category, > 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {self.rho}")
        if not self.gamma > 0.0:
            raise ValueError(f"gamma must be > 0, got {self.gamma}")
