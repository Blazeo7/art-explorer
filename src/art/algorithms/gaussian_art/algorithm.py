from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from art.algorithms.base import BaseART
from art.algorithms.gaussian_art import events as ev
from art.algorithms.gaussian_art.parameters import GaussianARTParameters
from art.core.category import Category
from art.core.gaussian import gaussian_choice, gaussian_match, gaussian_update
from art.core.vector import as_vector
from art.execution.events import Event


class GaussianARTPhase(str, Enum):
    IDLE = "IDLE"
    CHOICE = "CHOICE"
    SELECTION = "SELECTION"
    VIGILANCE = "VIGILANCE"
    REJECTION = "REJECTION"
    RESONANCE = "RESONANCE"
    LEARNING = "LEARNING"
    FINISHED = "FINISHED"


@dataclass
class GaussianCategory:
    """Gaussian ART category: mean μ, standard deviation σ (per dimension), learned-input count n."""

    id: int
    mean: np.ndarray
    std: np.ndarray
    count: int = 1

    def __post_init__(self) -> None:
        self.mean = np.array(self.mean, dtype=float, copy=True)
        self.std = np.array(self.std, dtype=float, copy=True)
        self.count = int(self.count)


@dataclass
class GaussianARTState:
    phase: GaussianARTPhase = GaussianARTPhase.IDLE
    input_index: int = -1
    input: Optional[np.ndarray] = None
    gaussians: List[GaussianCategory] = field(default_factory=list)
    choices: Dict[int, float] = field(default_factory=dict)
    rejected: List[int] = field(default_factory=list)
    selected_id: Optional[int] = None
    match_value: Optional[float] = None


class GaussianART(BaseART):
    """Gaussian ART (Williamson, 1996).

    Same search as Fuzzy ART (choice, vigilance, reset, resonance, learning),
    but each category is an axis-aligned Gaussian. Choice is the Bayesian
    discriminant log p(x|j) + log P(j); the vigilance test compares the
    unnormalised likelihood exp(-½‖(x - μ)/σ‖²) with ρ; learning updates the
    running mean and standard deviation. `categories` exposes each Gaussian as
    a `Category` whose weight is [μ_1 … μ_M, σ_1 … σ_M, n].
    """

    def __init__(self, parameters: Optional[GaussianARTParameters | Mapping] = None) -> None:
        self._parameters: Optional[GaussianARTParameters] = None
        self._state = GaussianARTState()
        if parameters is not None:
            self.initialize(parameters)

    # ------------------------------------------------------------------ BaseART

    def initialize(self, parameters: Any) -> None:
        if isinstance(parameters, GaussianARTParameters):
            params = parameters
        elif isinstance(parameters, Mapping):
            params = GaussianARTParameters(**parameters)
        else:
            raise TypeError("parameters must be GaussianARTParameters or a mapping")
        self._parameters = params
        self._state = GaussianARTState()

    def start_input(self, input_vector: Any) -> None:
        self._require_parameters()
        if self._state.phase not in (GaussianARTPhase.IDLE, GaussianARTPhase.FINISHED):
            raise RuntimeError("Cannot start a new input while another is being processed")
        x = as_vector(input_vector, "input_vector")
        s = self._state
        if s.gaussians and s.gaussians[0].mean.shape != x.shape:
            raise ValueError(
                f"Input dimension {x.size} does not match category dimension {s.gaussians[0].mean.size}"
            )
        s.input_index += 1
        s.input = x
        s.choices = {}
        s.rejected = []
        s.selected_id = None
        s.match_value = None
        s.phase = GaussianARTPhase.CHOICE

    def step(self) -> Event:
        self._require_parameters()
        handlers = {
            GaussianARTPhase.CHOICE: self._step_choice,
            GaussianARTPhase.SELECTION: self._step_selection,
            GaussianARTPhase.VIGILANCE: self._step_vigilance,
            GaussianARTPhase.REJECTION: self._step_rejection,
            GaussianARTPhase.RESONANCE: self._step_resonance,
            GaussianARTPhase.LEARNING: self._step_learning,
        }
        handler = handlers.get(self._state.phase)
        if handler is None:
            raise RuntimeError(f"No transition available in phase {self._state.phase.value}")
        return handler()

    def get_state(self) -> GaussianARTState:
        return copy.deepcopy(self._state)

    def restore_state(self, state: GaussianARTState) -> None:
        if not isinstance(state, GaussianARTState):
            raise TypeError("state must be a GaussianARTState")
        self._state = copy.deepcopy(state)

    def is_finished(self) -> bool:
        return self._state.phase in (GaussianARTPhase.IDLE, GaussianARTPhase.FINISHED)

    def reset(self) -> None:
        self._state = GaussianARTState()

    @property
    def phase(self) -> str:
        return self._state.phase.value

    # --------------------------------------------------------------- accessors

    @property
    def parameters(self) -> Optional[GaussianARTParameters]:
        return self._parameters

    @property
    def gaussians(self) -> List[GaussianCategory]:
        return copy.deepcopy(self._state.gaussians)

    @property
    def categories(self) -> List[Category]:
        return [Category(g.id, np.concatenate([g.mean, g.std, [g.count]])) for g in self._state.gaussians]

    def predict(self, inputs: Any, chunk_size: int = 4096) -> np.ndarray:
        """Category each input would resonate with (-1 = a new one would be created)."""
        p = self._require_parameters()
        x = np.atleast_2d(np.asarray(inputs, dtype=float))
        result = np.full(x.shape[0], -1, dtype=int)
        gaussians = self._state.gaussians
        if not gaussians or x.shape[0] == 0:
            return result
        means = np.stack([g.mean for g in gaussians])
        if x.shape[1] != means.shape[1]:
            raise ValueError(f"Input dimension {x.shape[1]} does not match category dimension {means.shape[1]}")
        stds = np.stack([g.std for g in gaussians])
        counts = np.array([g.count for g in gaussians], dtype=float)
        ids = np.array([g.id for g in gaussians], dtype=int)
        m = means.shape[1]
        offset = -np.log(stds).sum(axis=1) - 0.5 * m * math.log(2.0 * math.pi) + np.log(counts / counts.sum())
        for start in range(0, x.shape[0], chunk_size):
            block = x[start : start + chunk_size]
            z = (block[:, None, :] - means[None, :, :]) / stds[None, :, :]
            q = np.sum(z * z, axis=2)
            choice = -0.5 * q + offset[None, :]
            match = np.exp(-0.5 * q)
            choice = np.where(match >= p.rho, choice, -np.inf)
            best = np.argmax(choice, axis=1)
            accepted = np.isfinite(choice[np.arange(len(block)), best])
            result[start : start + chunk_size] = np.where(accepted, ids[best], -1)
        return result

    # -------------------------------------------------------------- transitions

    def _step_choice(self) -> Event:
        s = self._state
        total = sum(g.count for g in s.gaussians)
        s.choices = {g.id: gaussian_choice(s.input, g.mean, g.std, g.count / total) for g in s.gaussians}
        s.phase = GaussianARTPhase.SELECTION
        return ev.choice_calculated(s.input_index, s.choices)

    def _step_selection(self) -> Event:
        s, p = self._state, self._parameters
        candidates = [g.id for g in s.gaussians if g.id not in s.rejected]

        if not candidates:
            new_id = len(s.gaussians)
            std = np.full(s.input.shape, p.gamma)
            s.gaussians.append(GaussianCategory(new_id, s.input, std, 1))
            s.selected_id = new_id
            s.phase = GaussianARTPhase.FINISHED
            return ev.category_created(s.input_index, new_id, s.input.tolist(), std.tolist())

        winner = candidates[0]
        for cid in candidates[1:]:
            if s.choices[cid] > s.choices[winner]:
                winner = cid
        s.selected_id = winner
        s.phase = GaussianARTPhase.VIGILANCE
        return ev.category_selected(s.input_index, winner, s.choices[winner])

    def _step_vigilance(self) -> Event:
        s, p = self._state, self._parameters
        g = self._gaussian(s.selected_id)
        s.match_value = gaussian_match(s.input, g.mean, g.std)
        passed = s.match_value >= p.rho
        s.phase = GaussianARTPhase.RESONANCE if passed else GaussianARTPhase.REJECTION
        return ev.vigilance_tested(s.input_index, g.id, s.match_value, p.rho, passed)

    def _step_rejection(self) -> Event:
        s, p = self._state, self._parameters
        rejected_id = s.selected_id
        s.rejected.append(rejected_id)
        remaining = [g.id for g in s.gaussians if g.id not in s.rejected]
        s.selected_id = None
        s.phase = GaussianARTPhase.SELECTION
        return ev.category_rejected(s.input_index, rejected_id, s.match_value, p.rho, remaining)

    def _step_resonance(self) -> Event:
        s = self._state
        s.phase = GaussianARTPhase.LEARNING
        return ev.resonance(s.input_index, s.selected_id, s.match_value)

    def _step_learning(self) -> Event:
        s = self._state
        g = self._gaussian(s.selected_id)
        old_mean, old_std = g.mean.copy(), g.std.copy()
        g.mean, g.std, g.count = gaussian_update(s.input, g.mean, g.std, g.count)
        s.phase = GaussianARTPhase.FINISHED
        return ev.weights_updated(
            s.input_index, g.id, old_mean.tolist(), old_std.tolist(), g.mean.tolist(), g.std.tolist(), g.count
        )

    # ------------------------------------------------------------------ helpers

    def _gaussian(self, category_id: Optional[int]) -> GaussianCategory:
        for g in self._state.gaussians:
            if g.id == category_id:
                return g
        raise KeyError(f"Unknown category id {category_id}")

    def _require_parameters(self) -> GaussianARTParameters:
        if self._parameters is None:
            raise RuntimeError("Algorithm not initialized; call initialize(parameters) first")
        return self._parameters
