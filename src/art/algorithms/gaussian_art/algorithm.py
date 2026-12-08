from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from art.algorithms.gaussian_art.parameters import GaussianARTParameters
from art.algorithms.search_art import SearchART, SearchEventType, SearchPhase, SearchState
from art.core.category import Category
from art.core.gaussian import gaussian_update

GaussianARTPhase = SearchPhase
GaussianARTEventType = SearchEventType


@dataclass
class GaussianCategory:
    """Gaussian ART category: mean μ, standard deviation σ (per dimension), learned-input count n
    and an optional cluster label."""

    id: int
    mean: np.ndarray
    std: np.ndarray
    count: int = 1
    cluster: Optional[int] = None

    def __post_init__(self) -> None:
        self.mean = np.array(self.mean, dtype=float, copy=True)
        self.std = np.array(self.std, dtype=float, copy=True)
        self.count = int(self.count)


@dataclass
class GaussianARTState(SearchState):
    """Categories are `GaussianCategory`s on the raw input."""

    @property
    def gaussians(self) -> List[GaussianCategory]:
        return self.categories

    @gaussians.setter
    def gaussians(self, value: List[GaussianCategory]) -> None:
        self.categories = value


class GaussianART(SearchART):
    """Gaussian ART (Williamson, 1996).

    Same search as Fuzzy ART, but each category is an axis-aligned Gaussian.
    With q_j = Σ ((x - μ_j) / σ_j)²:

    * choice T_j = log p(x|j) + log P(j), the prior P(j) = n_j / Σ n being
      shared by all categories (hence the hooks see all of them at once)
    * match  M_j = exp(-½ q_j), the unnormalised likelihood
    * learning updates the running mean and standard deviation (no learning rate)
    * a new category has μ = x, σ = γ, n = 1.

    `categories` exposes each Gaussian as a `Category` whose weight is
    [μ_1 … μ_M, σ_1 … σ_M, n].
    """

    parameters_class = GaussianARTParameters
    state_class = GaussianARTState

    @property
    def gaussians(self) -> List[GaussianCategory]:
        return copy.deepcopy(self._state.gaussians)

    # ------------------------------------------------------------------ hooks

    def _input_size(self, record: GaussianCategory) -> int:
        return record.mean.size

    def _mahalanobis_sq(self, inputs: np.ndarray) -> np.ndarray:
        """q_j for every input and category."""
        gaussians = self._state.gaussians
        means = np.stack([g.mean for g in gaussians])
        stds = np.stack([g.std for g in gaussians])
        z = (inputs[:, None, :] - means[None, :, :]) / stds[None, :, :]
        return np.sum(z * z, axis=2)

    def _choices(self, inputs: np.ndarray) -> np.ndarray:
        gaussians = self._state.gaussians
        total = sum(g.count for g in gaussians)
        half_log_2pi = 0.5 * inputs.shape[1] * math.log(2.0 * math.pi)
        log_norm = np.array([float(np.sum(np.log(g.std))) + half_log_2pi for g in gaussians])
        log_prior = np.array([math.log(g.count / total) for g in gaussians])
        return (-0.5 * self._mahalanobis_sq(inputs) - log_norm) + log_prior

    def _matches(self, inputs: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * self._mahalanobis_sq(inputs))

    def _new_category(self, new_id: int, x: np.ndarray, cluster: Optional[int]) -> GaussianCategory:
        return GaussianCategory(new_id, x, np.full(x.shape, self._parameters.gamma), 1, cluster)

    def _creation_data(self, record: GaussianCategory) -> Dict[str, Any]:
        return {"mean": record.mean.tolist(), "std": record.std.tolist(), "count": record.count}

    def _learn(self, record: GaussianCategory, x: np.ndarray) -> Dict[str, Any]:
        old_mean, old_std = record.mean.copy(), record.std.copy()
        record.mean, record.std, record.count = gaussian_update(x, record.mean, record.std, record.count)
        return {
            "old_mean": old_mean.tolist(),
            "old_std": old_std.tolist(),
            "new_mean": record.mean.tolist(),
            "new_std": record.std.tolist(),
            "count": record.count,
        }

    def _as_category(self, record: GaussianCategory) -> Category:
        return Category(record.id, np.concatenate([record.mean, record.std, [record.count]]), record.cluster)
