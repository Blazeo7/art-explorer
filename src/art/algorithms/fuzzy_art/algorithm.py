from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from art.algorithms.fuzzy_art.parameters import FuzzyARTParameters
from art.algorithms.search_art import SearchART, SearchEventType, SearchPhase, SearchState
from art.core.category import Category
from art.core.functions import weight_update
from art.core.vector import validate_unit_range

FuzzyARTPhase = SearchPhase
FuzzyARTEventType = SearchEventType


@dataclass
class FuzzyARTState(SearchState):
    """Categories are `Category` records whose weight lives in the coded input space."""

    @property
    def coded_input(self) -> Optional[np.ndarray]:
        return self.input

    @coded_input.setter
    def coded_input(self, value: Optional[np.ndarray]) -> None:
        self.input = value


class FuzzyART(SearchART):
    """Fuzzy ART (Carpenter, Grossberg & Rosen, 1991).

    A category is a box: its weight w = (u, 1 - v) stores the lower corner u
    and upper corner v. With I the complement-coded input and ∧ the fuzzy AND
    (component-wise minimum):

    * choice T_j = |I ∧ w_j| / (α + |w_j|)
    * match  M_j = |I ∧ w_j| / |I|
    * learning w_J ← β (I ∧ w_J) + (1 - β) w_J
    * a new category has w = I.
    """

    parameters_class = FuzzyARTParameters
    state_class = FuzzyARTState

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

    def _new_category(self, new_id: int, x: np.ndarray, cluster: Optional[int]) -> Category:
        return Category(new_id, x, cluster)

    def _creation_data(self, record: Category) -> Dict[str, Any]:
        return {"weight": record.weight.tolist()}

    def _learn(self, record: Category, x: np.ndarray) -> Dict[str, Any]:
        beta = self._parameters.beta
        old_weight = record.weight.copy()
        record.weight = weight_update(x, record.weight, beta)
        return {"old_weight": old_weight.tolist(), "new_weight": record.weight.tolist(), "beta": beta}

    def _as_category(self, record: Category) -> Category:
        return record.copy()
