from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FuzzyARTParameters:
    alpha: float = 0.001  # choice parameter, > 0
    beta: float = 1.0     # learning rate, in (0, 1]
    rho: float = 0.75     # vigilance, in [0, 1]
    complement_coding: bool = True

    def __post_init__(self) -> None:
        if not self.alpha > 0.0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if not 0.0 < self.beta <= 1.0:
            raise ValueError(f"beta must be in (0, 1], got {self.beta}")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {self.rho}")
