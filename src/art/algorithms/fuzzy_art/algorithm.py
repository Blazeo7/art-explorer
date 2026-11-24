from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

from art.algorithms.base import BaseART
from art.algorithms.fuzzy_art import events as ev
from art.algorithms.fuzzy_art.parameters import FuzzyARTParameters
from art.core.category import Category
from art.core.complement_coding import complement_code
from art.core.functions import choice_function, match_function, weight_update
from art.core.vector import as_vector, validate_unit_range
from art.execution.events import Event


class FuzzyARTPhase(str, Enum):
    IDLE = "IDLE"
    CHOICE = "CHOICE"
    SELECTION = "SELECTION"
    VIGILANCE = "VIGILANCE"
    REJECTION = "REJECTION"
    RESONANCE = "RESONANCE"
    LEARNING = "LEARNING"
    FINISHED = "FINISHED"


@dataclass
class FuzzyARTState:
    phase: FuzzyARTPhase = FuzzyARTPhase.IDLE
    input_index: int = -1
    raw_input: Optional[np.ndarray] = None
    coded_input: Optional[np.ndarray] = None
    categories: List[Category] = field(default_factory=list)
    choices: Dict[int, float] = field(default_factory=dict)
    rejected: List[int] = field(default_factory=list)
    selected_id: Optional[int] = None
    match_value: Optional[float] = None


class FuzzyART(BaseART):
    """Fuzzy ART (Carpenter, Grossberg & Rosen, 1991).

    Subclasses can reuse the whole search by overriding the small hooks:
    `parameters_class`, `_handlers`, `_create_unmatched_category` and
    `_acceptance_threshold` (see DualVigilanceFuzzyART).
    """

    parameters_class = FuzzyARTParameters

    def __init__(self, parameters: Optional[FuzzyARTParameters | Mapping] = None) -> None:
        self._parameters: Optional[FuzzyARTParameters] = None
        self._state = FuzzyARTState()
        if parameters is not None:
            self.initialize(parameters)

    # ------------------------------------------------------------------ BaseART

    def initialize(self, parameters: Any) -> None:
        cls = self.parameters_class
        if isinstance(parameters, cls):
            params = parameters
        elif isinstance(parameters, Mapping):
            params = cls(**parameters)
        else:
            raise TypeError(f"parameters must be {cls.__name__} or a mapping")
        self._parameters = params
        self._state = FuzzyARTState()

    def start_input(self, input_vector: Any) -> None:
        params = self._require_parameters()
        if self._state.phase not in (FuzzyARTPhase.IDLE, FuzzyARTPhase.FINISHED):
            raise RuntimeError("Cannot start a new input while another is being processed")

        raw = as_vector(input_vector, "input_vector")
        unit = validate_unit_range(params.squash(raw), "input_vector")
        coded = complement_code(unit) if params.complement_coding else unit
        if self._state.categories and self._state.categories[0].weight.shape != coded.shape:
            raise ValueError(
                f"Input dimension {coded.size} does not match category dimension "
                f"{self._state.categories[0].weight.size}"
            )

        s = self._state
        s.input_index += 1
        s.raw_input = raw
        s.coded_input = coded
        s.choices = {}
        s.rejected = []
        s.selected_id = None
        s.match_value = None
        s.phase = FuzzyARTPhase.CHOICE

    def step(self) -> Event:
        self._require_parameters()
        handler = self._handlers().get(self._state.phase)
        if handler is None:
            raise RuntimeError(f"No transition available in phase {self._state.phase.value}")
        return handler()

    def get_state(self) -> FuzzyARTState:
        return copy.deepcopy(self._state)

    def restore_state(self, state: FuzzyARTState) -> None:
        if not isinstance(state, FuzzyARTState):
            raise TypeError("state must be a FuzzyARTState")
        self._state = copy.deepcopy(state)

    def is_finished(self) -> bool:
        return self._state.phase in (FuzzyARTPhase.IDLE, FuzzyARTPhase.FINISHED)

    def reset(self) -> None:
        self._state = FuzzyARTState()

    @property
    def phase(self) -> str:
        return self._state.phase.value

    def _handlers(self) -> Dict[Any, Callable[[], Event]]:
        """Phase → transition. Subclasses may add phases."""
        return {
            FuzzyARTPhase.CHOICE: self._step_choice,
            FuzzyARTPhase.SELECTION: self._step_selection,
            FuzzyARTPhase.VIGILANCE: self._step_vigilance,
            FuzzyARTPhase.REJECTION: self._step_rejection,
            FuzzyARTPhase.RESONANCE: self._step_resonance,
            FuzzyARTPhase.LEARNING: self._step_learning,
        }

    # --------------------------------------------------------------- accessors

    @property
    def parameters(self) -> Optional[FuzzyARTParameters]:
        return self._parameters

    @property
    def categories(self) -> List[Category]:
        return [c.copy() for c in self._state.categories]

    def predict(self, inputs: Any, chunk_size: int = 4096) -> np.ndarray:
        """Category each input would resonate with (-1 = a new one would be created).

        Equivalent to running the search (choice, vigilance, reset) without
        learning: the winner is the category with the highest choice value among
        those that pass the vigilance test.
        """
        p = self._require_parameters()
        x = np.atleast_2d(np.asarray(inputs, dtype=float))
        result = np.full(x.shape[0], -1, dtype=int)
        categories = self._state.categories
        if not categories or x.shape[0] == 0:
            return result
        x = validate_unit_range(p.squash(x), "inputs")
        coded = np.hstack([x, 1.0 - x]) if p.complement_coding else x
        weights = np.stack([c.weight for c in categories])
        if coded.shape[1] != weights.shape[1]:
            raise ValueError(
                f"Input dimension {coded.shape[1]} does not match category dimension {weights.shape[1]}"
            )
        ids = np.array([c.id for c in categories], dtype=int)
        weight_norms = weights.sum(axis=1)
        for start in range(0, coded.shape[0], chunk_size):
            block = coded[start : start + chunk_size]
            overlap = np.minimum(block[:, None, :], weights[None, :, :]).sum(axis=2)
            choice = overlap / (p.alpha + weight_norms)
            norms = block.sum(axis=1, keepdims=True)
            match = np.divide(overlap, norms, out=np.ones_like(overlap), where=norms > 0.0)
            choice = np.where(match >= self._acceptance_threshold(), choice, -np.inf)
            best = np.argmax(choice, axis=1)
            accepted = np.isfinite(choice[np.arange(len(block)), best])
            result[start : start + chunk_size] = np.where(accepted, ids[best], -1)
        return result

    # -------------------------------------------------------------- transitions

    def _step_choice(self) -> Event:
        s, p = self._state, self._parameters
        s.choices = {c.id: choice_function(s.coded_input, c.weight, p.alpha) for c in s.categories}
        s.phase = FuzzyARTPhase.SELECTION
        return ev.choice_calculated(s.input_index, s.choices)

    def _step_selection(self) -> Event:
        s = self._state
        candidates = [c.id for c in s.categories if c.id not in s.rejected]

        if not candidates:
            return self._create_unmatched_category()

        winner = candidates[0]
        for cid in candidates[1:]:
            if s.choices[cid] > s.choices[winner]:
                winner = cid
        s.selected_id = winner
        s.phase = FuzzyARTPhase.VIGILANCE
        return ev.category_selected(s.input_index, winner, s.choices[winner])

    def _step_vigilance(self) -> Event:
        s, p = self._state, self._parameters
        category = self._category(s.selected_id)
        s.match_value = match_function(s.coded_input, category.weight)
        passed = s.match_value >= p.rho
        s.phase = FuzzyARTPhase.RESONANCE if passed else FuzzyARTPhase.REJECTION
        return ev.vigilance_tested(s.input_index, category.id, s.match_value, p.rho, passed)

    def _step_rejection(self) -> Event:
        s = self._state
        rejected_id = s.selected_id
        s.rejected.append(rejected_id)
        remaining = [c.id for c in s.categories if c.id not in s.rejected]
        s.selected_id = None
        s.phase = FuzzyARTPhase.SELECTION
        return ev.category_rejected(s.input_index, rejected_id, s.match_value, self._acceptance_threshold(), remaining)

    def _step_resonance(self) -> Event:
        s = self._state
        s.phase = FuzzyARTPhase.LEARNING
        return ev.resonance(s.input_index, s.selected_id, s.match_value)

    def _step_learning(self) -> Event:
        s, p = self._state, self._parameters
        category = self._category(s.selected_id)
        old_weight = category.weight.copy()
        category.weight = weight_update(s.coded_input, category.weight, p.beta)
        s.phase = FuzzyARTPhase.FINISHED
        return ev.weights_updated(
            s.input_index, category.id, old_weight.tolist(), category.weight.tolist(), p.beta
        )

    # ------------------------------------------------------------------ hooks

    def _create_category(self, cluster: Optional[int] = None, **event_data: Any) -> Event:
        """Commit a new category with weight = current input and finish the input."""
        s = self._state
        new_id = len(s.categories)
        category = Category(new_id, s.coded_input, cluster)
        s.categories.append(category)
        s.selected_id = new_id
        s.phase = FuzzyARTPhase.FINISHED
        if cluster is not None:
            event_data["cluster"] = cluster
        return ev.category_created(s.input_index, new_id, category.weight.tolist(), **event_data)

    def _create_unmatched_category(self) -> Event:
        """Called when every category was rejected."""
        return self._create_category()

    def _acceptance_threshold(self) -> float:
        """Lowest match value with which a category can still take the input (used by reset and predict)."""
        return self._parameters.rho

    # ------------------------------------------------------------------ helpers

    def _category(self, category_id: Optional[int]) -> Category:
        for c in self._state.categories:
            if c.id == category_id:
                return c
        raise KeyError(f"Unknown category id {category_id}")

    def _require_parameters(self) -> FuzzyARTParameters:
        if self._parameters is None:
            raise RuntimeError("Algorithm not initialized; call initialize(parameters) first")
        return self._parameters
