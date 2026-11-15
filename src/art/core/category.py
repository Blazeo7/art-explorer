from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Category:
    """Generic ART category: an ID and a weight vector."""

    id: int
    weight: np.ndarray

    def __post_init__(self) -> None:
        self.weight = np.array(self.weight, dtype=float, copy=True)

    def copy(self) -> "Category":
        return Category(self.id, self.weight.copy())
