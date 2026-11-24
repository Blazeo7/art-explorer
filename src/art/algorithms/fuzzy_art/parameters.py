from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from art.core.scaling import sigmoid


@dataclass(frozen=True)
class FuzzyARTParameters:
    alpha: float = 0.001  # choice parameter, > 0
    beta: float = 1.0     # learning rate, in (0, 1]
    rho: float = 0.75     # vigilance, in [0, 1]
    complement_coding: bool = True
    # Unbounded inputs: when sigmoid_scale is set, every input feature is first squashed into (0, 1)
    # by σ(x) = 1 / (1 + exp(-(x - sigmoid_center) / sigmoid_scale)). None = inputs must lie in [0, 1].
    sigmoid_center: float = 0.0
    sigmoid_scale: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.alpha > 0.0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if not 0.0 < self.beta <= 1.0:
            raise ValueError(f"beta must be in (0, 1], got {self.beta}")
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {self.rho}")
        if self.sigmoid_scale is not None and not self.sigmoid_scale > 0.0:
            raise ValueError(f"sigmoid_scale must be > 0, got {self.sigmoid_scale}")

    def squash(self, x):
        """Map raw inputs into [0, 1] (identity when no sigmoid is configured)."""
        if self.sigmoid_scale is None:
            return x
        return sigmoid(x, self.sigmoid_center, self.sigmoid_scale)
