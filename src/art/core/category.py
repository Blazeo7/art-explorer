from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Category:
    """Generic ART category: an ID, a weight vector, an optional cluster and an optional class label.

    `cluster` is used by variants that group several categories into one
    cluster (dual vigilance); None means the category is its own cluster.
    `label` is the class a supervised variant (ARTMAP) maps the category to.
    """

    id: int
    weight: np.ndarray
    cluster: Optional[int] = None
    label: Optional[int] = None

    def __post_init__(self) -> None:
        self.weight = np.array(self.weight, dtype=float, copy=True)

    def copy(self) -> "Category":
        return Category(self.id, self.weight.copy(), self.cluster, self.label)
