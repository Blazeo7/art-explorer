from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from art.algorithms.base import BaseART
from art.algorithms.hypersphere_art import events as ev
from art.algorithms.hypersphere_art.parameters import HypersphereARTParameters
from art.core.category import Category
from art.core.hypersphere import hypersphere_choice, hypersphere_match, hypersphere_update
from art.core.vector import as_vector
from art.execution.events import Event


class HypersphereARTPhase(str, Enum):
    IDLE = "IDLE"
    CHOICE = "CHOICE"
    SELECTION = "SELECTION"
    VIGILANCE = "VIGILANCE"
    REJECTION = "REJECTION"
    RESONANCE = "RESONANCE"
    LEARNING = "LEARNING"
    FINISHED = "FINISHED"


@dataclass
class Hypersphere:
    """Hypersphere ART category: centre m and radius R."""

    id: int
    center: np.ndarray
    radius: float = 0.0

    def __post_init__(self) -> None:
        self.center = np.array(self.center, dtype=float, copy=True)
        self.radius = float(self.radius)


@dataclass
class HypersphereARTState:
    phase: HypersphereARTPhase = HypersphereARTPhase.IDLE
    input_index: int = -1
    input: Optional[np.ndarray] = None
    r_bar: Optional[float] = None  # radial extent in use, fixed by the first input
    spheres: List[Hypersphere] = field(default_factory=list)
    choices: Dict[int, float] = field(default_factory=dict)
    rejected: List[int] = field(default_factory=list)
    selected_id: Optional[int] = None
    match_value: Optional[float] = None


class HypersphereART(BaseART):
    """Hypersphere ART (Anagnostopoulos & Georgiopoulos, 2000).

    Same search as Fuzzy ART (choice, vigilance, reset, resonance, learning),
    but categories are hyperspheres in the raw input space; no complement
    coding is needed. `categories` exposes each sphere as a `Category` whose
    weight is the centre followed by the radius: [m_1, ..., m_M, R].
    """

    def __init__(self, parameters: Optional[HypersphereARTParameters | Mapping] = None) -> None:
        self._parameters: Optional[HypersphereARTParameters] = None
        self._state = HypersphereARTState()
        if parameters is not None:
            self.initialize(parameters)

    # ------------------------------------------------------------------ BaseART

    def initialize(self, parameters: Any) -> None:
        if isinstance(parameters, HypersphereARTParameters):
            params = parameters
        elif isinstance(parameters, Mapping):
            params = HypersphereARTParameters(**parameters)
        else:
            raise TypeError("parameters must be HypersphereARTParameters or a mapping")
        self._parameters = params
        self._state = HypersphereARTState()

    def start_input(self, input_vector: Any) -> None:
        params = self._require_parameters()
        if self._state.phase not in (HypersphereARTPhase.IDLE, HypersphereARTPhase.FINISHED):
            raise RuntimeError("Cannot start a new input while another is being processed")

        x = as_vector(input_vector, "input_vector")
        s = self._state
        if s.spheres and s.spheres[0].center.shape != x.shape:
            raise ValueError(
                f"Input dimension {x.size} does not match category dimension {s.spheres[0].center.size}"
            )
        if s.r_bar is None:
            s.r_bar = params.radial_extent(x.size)

        s.input_index += 1
        s.input = x
        s.choices = {}
        s.rejected = []
        s.selected_id = None
        s.match_value = None
        s.phase = HypersphereARTPhase.CHOICE

    def step(self) -> Event:
        self._require_parameters()
        handlers = {
            HypersphereARTPhase.CHOICE: self._step_choice,
            HypersphereARTPhase.SELECTION: self._step_selection,
            HypersphereARTPhase.VIGILANCE: self._step_vigilance,
            HypersphereARTPhase.REJECTION: self._step_rejection,
            HypersphereARTPhase.RESONANCE: self._step_resonance,
            HypersphereARTPhase.LEARNING: self._step_learning,
        }
        handler = handlers.get(self._state.phase)
        if handler is None:
            raise RuntimeError(f"No transition available in phase {self._state.phase.value}")
        return handler()

    def get_state(self) -> HypersphereARTState:
        return copy.deepcopy(self._state)

    def restore_state(self, state: HypersphereARTState) -> None:
        if not isinstance(state, HypersphereARTState):
            raise TypeError("state must be a HypersphereARTState")
        self._state = copy.deepcopy(state)

    def is_finished(self) -> bool:
        return self._state.phase in (HypersphereARTPhase.IDLE, HypersphereARTPhase.FINISHED)

    def reset(self) -> None:
        self._state = HypersphereARTState()

    @property
    def phase(self) -> str:
        return self._state.phase.value

    # --------------------------------------------------------------- accessors

    @property
    def parameters(self) -> Optional[HypersphereARTParameters]:
        return self._parameters

    @property
    def spheres(self) -> List[Hypersphere]:
        return copy.deepcopy(self._state.spheres)

    @property
    def radial_extent(self) -> Optional[float]:
        return self._state.r_bar

    @property
    def categories(self) -> List[Category]:
        return [Category(h.id, np.append(h.center, h.radius)) for h in self._state.spheres]

    def predict(self, inputs: Any, chunk_size: int = 4096) -> np.ndarray:
        """Category each input would resonate with (-1 = a new one would be created)."""
        p = self._require_parameters()
        x = np.atleast_2d(np.asarray(inputs, dtype=float))
        result = np.full(x.shape[0], -1, dtype=int)
        spheres = self._state.spheres
        if not spheres or x.shape[0] == 0:
            return result
        centers = np.stack([h.center for h in spheres])
        if x.shape[1] != centers.shape[1]:
            raise ValueError(f"Input dimension {x.shape[1]} does not match category dimension {centers.shape[1]}")
        radii = np.array([h.radius for h in spheres])
        ids = np.array([h.id for h in spheres], dtype=int)
        r_bar = self._state.r_bar
        for start in range(0, x.shape[0], chunk_size):
            block = x[start : start + chunk_size]
            dist = np.linalg.norm(block[:, None, :] - centers[None, :, :], axis=2)
            reach = np.maximum(radii[None, :], dist)
            choice = (r_bar - reach) / (r_bar - radii[None, :] + p.alpha)
            match = 1.0 - reach / r_bar
            choice = np.where(match >= p.rho, choice, -np.inf)
            best = np.argmax(choice, axis=1)
            accepted = np.isfinite(choice[np.arange(len(block)), best])
            result[start : start + chunk_size] = np.where(accepted, ids[best], -1)
        return result

    # -------------------------------------------------------------- transitions

    def _step_choice(self) -> Event:
        s, p = self._state, self._parameters
        s.choices = {h.id: hypersphere_choice(s.input, h.center, h.radius, s.r_bar, p.alpha) for h in s.spheres}
        s.phase = HypersphereARTPhase.SELECTION
        return ev.choice_calculated(s.input_index, s.choices)

    def _step_selection(self) -> Event:
        s = self._state
        candidates = [h.id for h in s.spheres if h.id not in s.rejected]

        if not candidates:
            new_id = len(s.spheres)
            s.spheres.append(Hypersphere(new_id, s.input, 0.0))
            s.selected_id = new_id
            s.phase = HypersphereARTPhase.FINISHED
            return ev.category_created(s.input_index, new_id, s.input.tolist())

        winner = candidates[0]
        for cid in candidates[1:]:
            if s.choices[cid] > s.choices[winner]:
                winner = cid
        s.selected_id = winner
        s.phase = HypersphereARTPhase.VIGILANCE
        return ev.category_selected(s.input_index, winner, s.choices[winner])

    def _step_vigilance(self) -> Event:
        s, p = self._state, self._parameters
        sphere = self._sphere(s.selected_id)
        s.match_value = hypersphere_match(s.input, sphere.center, sphere.radius, s.r_bar)
        passed = s.match_value >= p.rho
        s.phase = HypersphereARTPhase.RESONANCE if passed else HypersphereARTPhase.REJECTION
        return ev.vigilance_tested(s.input_index, sphere.id, s.match_value, p.rho, passed)

    def _step_rejection(self) -> Event:
        s, p = self._state, self._parameters
        rejected_id = s.selected_id
        s.rejected.append(rejected_id)
        remaining = [h.id for h in s.spheres if h.id not in s.rejected]
        s.selected_id = None
        s.phase = HypersphereARTPhase.SELECTION
        return ev.category_rejected(s.input_index, rejected_id, s.match_value, p.rho, remaining)

    def _step_resonance(self) -> Event:
        s = self._state
        s.phase = HypersphereARTPhase.LEARNING
        return ev.resonance(s.input_index, s.selected_id, s.match_value)

    def _step_learning(self) -> Event:
        s, p = self._state, self._parameters
        sphere = self._sphere(s.selected_id)
        old_center, old_radius = sphere.center.copy(), sphere.radius
        sphere.center, sphere.radius = hypersphere_update(s.input, sphere.center, sphere.radius, p.beta)
        s.phase = HypersphereARTPhase.FINISHED
        return ev.weights_updated(
            s.input_index, sphere.id, old_center.tolist(), old_radius, sphere.center.tolist(), sphere.radius, p.beta
        )

    # ------------------------------------------------------------------ helpers

    def _sphere(self, category_id: Optional[int]) -> Hypersphere:
        for h in self._state.spheres:
            if h.id == category_id:
                return h
        raise KeyError(f"Unknown category id {category_id}")

    def _require_parameters(self) -> HypersphereARTParameters:
        if self._parameters is None:
            raise RuntimeError("Algorithm not initialized; call initialize(parameters) first")
        return self._parameters
