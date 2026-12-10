from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from art.algorithms.search import SearchART
from art.core.category import Category
from art.core.functions import weight_update
from art.core.scaling import sigmoid
from art.core.vector import validate_unit_range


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


class FuzzyART(SearchART):
    """Fuzzy ART (Carpenter, Grossberg & Rosen, 1991).

    A category is a box: its weight w = (u, 1 - v) stores the lower corner u
    and upper corner v. With I the complement-coded input and ∧ the fuzzy AND
    (component-wise minimum):

    * choice T_j = |I ∧ w_j| / (α + |w_j|)
    * match  M_j = |I ∧ w_j| / |I|
    * learning w_J ← β (I ∧ w_J) + (1 - β) w_J
    * a new category has w = I.

    Its records are `Category`s whose weight lives in the coded input space.
    """

    parameters_class = FuzzyARTParameters

    def _encode(self, x: np.ndarray) -> np.ndarray:
        p = self._parameters
        unit = validate_unit_range(p.squash(x), "input_vector" if x.ndim == 1 else "inputs")
        return np.concatenate([unit, 1.0 - unit], axis=-1) if p.complement_coding else unit

    def _input_size(self, record: Category) -> int:
        return record.weight.size

    def _overlaps(self, inputs: np.ndarray) -> np.ndarray:
        """|I ∧ w_j| for every input and category."""
        weights = np.stack([c.weight for c in self._state.categories])
        return np.minimum(inputs[:, None, :], weights[None, :, :]).sum(axis=2)

    def _choices(self, inputs: np.ndarray) -> np.ndarray:
        weight_norms = np.stack([c.weight for c in self._state.categories]).sum(axis=1)
        return self._overlaps(inputs) / (self._parameters.alpha + weight_norms)

    def _matches(self, inputs: np.ndarray) -> np.ndarray:
        overlap = self._overlaps(inputs)
        norms = inputs.sum(axis=1, keepdims=True)
        return np.divide(overlap, norms, out=np.ones_like(overlap), where=norms > 0.0)

    def _new_category(self, new_id: int, x: np.ndarray) -> Category:
        return Category(new_id, x)

    def _creation_data(self, record: Category) -> Dict[str, Any]:
        return {"weight": record.weight.tolist()}

    def _learn(self, record: Category, x: np.ndarray) -> Dict[str, Any]:
        beta = self._parameters.beta
        old_weight = record.weight.copy()
        record.weight = weight_update(x, record.weight, beta)
        return {"old_weight": old_weight.tolist(), "new_weight": record.weight.tolist(), "beta": beta}

    def _weight(self, record: Category) -> np.ndarray:
        return record.weight.copy()
