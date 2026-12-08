from __future__ import annotations

import copy
import dataclasses
from abc import abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

from art.algorithms import events as ev
from art.algorithms.base import BaseART
from art.core.category import Category
from art.core.vector import as_vector
from art.execution.events import Event


class SearchPhase(str, Enum):
    IDLE = "IDLE"
    CHOICE = "CHOICE"
    SELECTION = "SELECTION"
    VIGILANCE = "VIGILANCE"
    REJECTION = "REJECTION"
    RESONANCE = "RESONANCE"
    LEARNING = "LEARNING"
    FINISHED = "FINISHED"


@dataclass
class SearchState:
    """Full state of a SearchART. Variants may subclass it to add fields."""

    phase: Any = SearchPhase.IDLE  # a SearchPhase, or a phase a variant adds
    input_index: int = -1
    raw_input: Optional[np.ndarray] = None  # the input as given
    input: Optional[np.ndarray] = None  # the encoded input the categories work on
    label: Optional[int] = None  # the input's class, if it was given one (used by supervised variants)
    categories: List[Any] = field(default_factory=list)  # variant records; a category's id is its position
    choices: Dict[int, float] = field(default_factory=dict)
    rejected: List[int] = field(default_factory=list)
    selected_id: Optional[int] = None
    match_value: Optional[float] = None


class SearchART(BaseART):
    """The ART search shared by Fuzzy, Hypersphere and Gaussian ART.

    For each input: compute every category's choice value T (CHOICE), take the
    best candidate not yet rejected (SELECTION), test its match against the
    vigilance ρ (VIGILANCE), and either reset it and search again (REJECTION)
    or resonate and learn (RESONANCE → LEARNING). When every category has been
    rejected, SELECTION commits a new category for the input.

    This class owns that control flow, the state and the snapshots; a variant
    supplies only its math through these hooks:

    * `parameters_class`, `state_class`: what initialize() accepts / the state type
      (parameters must have a vigilance `rho`).
    * `_encode(x)`: raw input(s) → what the categories see (last axis = features).
    * `_input_size(record)`: encoded input size a category accepts.
    * `_choices(X)`, `_matches(X)`: (n_inputs, n_categories) arrays of T and match
      values of encoded inputs X against all categories. Used by the step-by-step
      search *and* by predict(), so both agree by construction. They see all
      categories at once (Gaussian ART's prior needs Σn) and are only called
      when at least one category exists.
    * `_new_category(new_id, x)` → record committed for input x. Records have
      `id`, `cluster` and `label` attributes; the search sets the last two.
    * `_creation_data(record)` → CATEGORY_CREATED payload.
    * `_learn(record, x)` → updates the record in place, returns the WEIGHTS_UPDATED payload.
    * `_weight(record)` → the flat weight vector of its `Category` view (see `categories`).

    Extensions (dual vigilance, ARTMAP) are mixins that override:
    `_vigilance()` (threshold of the match test, default ρ),
    `_acceptance_threshold()` (lowest match that keeps a candidate, default the vigilance),
    `_prediction_threshold()` (the same for predict(), default the acceptance threshold),
    `_handlers()` (add phases) and `_create_unmatched_category()` (what happens
    when everything was rejected).
    """

    parameters_class: type
    state_class: type = SearchState

    def __init__(self, parameters: Any = None) -> None:
        self._parameters: Any = None
        self._state = self.state_class()
        if parameters is not None:
            self.initialize(parameters)

    # ------------------------------------------------------------- variant hooks

    def _encode(self, x: np.ndarray) -> np.ndarray:
        return x

    @abstractmethod
    def _input_size(self, record: Any) -> int:
        ...

    @abstractmethod
    def _choices(self, inputs: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def _matches(self, inputs: np.ndarray) -> np.ndarray:
        ...

    @abstractmethod
    def _new_category(self, new_id: int, x: np.ndarray) -> Any:
        ...

    @abstractmethod
    def _creation_data(self, record: Any) -> Dict[str, Any]:
        ...

    @abstractmethod
    def _learn(self, record: Any, x: np.ndarray) -> Dict[str, Any]:
        ...

    @abstractmethod
    def _weight(self, record: Any) -> np.ndarray:
        ...

    # ---------------------------------------------------------- extension hooks

    def _vigilance(self) -> float:
        """Threshold the match test compares the candidate's match value with."""
        return self._parameters.rho

    def _acceptance_threshold(self) -> float:
        """Lowest match value with which a candidate is not reset."""
        return self._vigilance()

    def _prediction_threshold(self) -> float:
        """Lowest match value with which predict() still assigns an input to a category."""
        return self._acceptance_threshold()

    def _handlers(self) -> Dict[Any, Callable[[], Event]]:
        """Phase → transition. Subclasses may add phases."""
        return {
            SearchPhase.CHOICE: self._step_choice,
            SearchPhase.SELECTION: self._step_selection,
            SearchPhase.VIGILANCE: self._step_vigilance,
            SearchPhase.REJECTION: self._step_rejection,
            SearchPhase.RESONANCE: self._step_resonance,
            SearchPhase.LEARNING: self._step_learning,
        }

    def _create_unmatched_category(self) -> Event:
        """Called when every category was rejected."""
        return self._create_category()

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
        self._state = self.state_class()

    def start_input(self, input_vector: Any, label: Optional[int] = None) -> None:
        self._require_parameters()
        if not self.is_finished():
            raise RuntimeError("Cannot start a new input while another is being processed")

        raw = as_vector(input_vector, "input_vector")
        x = self._encode(raw)
        self._check_size(x.size)

        s = self._state
        s.input_index += 1
        s.raw_input = raw
        s.input = x
        s.label = None if label is None else int(label)
        s.choices = {}
        s.rejected = []
        s.selected_id = None
        s.match_value = None
        s.phase = SearchPhase.CHOICE

    def step(self) -> Event:
        self._require_parameters()
        handler = self._handlers().get(self._state.phase)
        if handler is None:
            raise RuntimeError(f"No transition available in phase {self._state.phase.value}")
        return handler()

    def get_state(self) -> SearchState:
        return copy.deepcopy(self._state)

    def restore_state(self, state: SearchState) -> None:
        if not isinstance(state, self.state_class):
            raise TypeError(f"state must be a {self.state_class.__name__}")
        self._state = copy.deepcopy(state)

    def is_finished(self) -> bool:
        return self._state.phase in (SearchPhase.IDLE, SearchPhase.FINISHED)

    def reset(self) -> None:
        self._state = self.state_class()

    @property
    def phase(self) -> str:
        return self._state.phase.value

    @property
    def parameters(self) -> Any:
        return self._parameters

    @property
    def categories(self) -> List[Category]:
        return [Category(r.id, self._weight(r), r.cluster, r.label) for r in self._state.categories]

    def predict(self, inputs: Any, chunk_size: int = 4096) -> np.ndarray:
        """Category each input would resonate with (-1 = a new one would be created).

        The search without learning: the winner is the category with the highest
        choice value among those whose match reaches the prediction threshold.
        """
        return self.classify(inputs, chunk_size)[0]

    def classify(self, inputs: Any, chunk_size: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        """predict() plus the winner's match value (NaN where no category accepts the input).

        Variants with a second threshold compare that match with ρ to tell whether
        the winner would learn the input itself.
        """
        self._require_parameters()
        x = np.atleast_2d(np.asarray(inputs, dtype=float))
        winners = np.full(x.shape[0], -1, dtype=int)
        match = np.full(x.shape[0], np.nan)
        if not self._state.categories or x.shape[0] == 0:
            return winners, match
        x = self._encode(x)
        self._check_size(x.shape[1])
        threshold = self._prediction_threshold()
        for start in range(0, x.shape[0], chunk_size):
            block = x[start : start + chunk_size]
            matches = self._matches(block)
            choice = np.where(matches >= threshold, self._choices(block), -np.inf)
            rows = np.arange(len(block))
            best = np.argmax(choice, axis=1)
            accepted = np.isfinite(choice[rows, best])
            winners[start : start + chunk_size] = np.where(accepted, best, -1)  # id == position
            match[start : start + chunk_size] = np.where(accepted, matches[rows, best], np.nan)
        return winners, match

    def evaluate(self, inputs: Any) -> tuple[np.ndarray, np.ndarray]:
        """(choices, matches) of raw inputs against every category, as the search computes them."""
        self._require_parameters()
        x = np.atleast_2d(np.asarray(inputs, dtype=float))
        n = len(self._state.categories)
        if n == 0 or x.shape[0] == 0:
            return np.empty((x.shape[0], n)), np.empty((x.shape[0], n))
        x = self._encode(x)
        self._check_size(x.shape[1])
        return self._choices(x), self._matches(x)

    # -------------------------------------------------------------- transitions

    def _step_choice(self) -> Event:
        s = self._state
        values = self._choices(s.input[None, :])[0] if s.categories else []
        s.choices = {cid: float(t) for cid, t in enumerate(values)}
        s.phase = SearchPhase.SELECTION
        return ev.choice_calculated(s.input_index, s.choices)

    def _step_selection(self) -> Event:
        s = self._state
        candidates = self._remaining()
        if not candidates:
            return self._create_unmatched_category()

        winner = candidates[0]
        for cid in candidates[1:]:
            if s.choices[cid] > s.choices[winner]:
                winner = cid
        s.selected_id = winner
        s.phase = SearchPhase.VIGILANCE
        return ev.category_selected(s.input_index, winner, s.choices[winner])

    def _step_vigilance(self) -> Event:
        s = self._state
        rho = self._vigilance()
        s.match_value = self._match(s.selected_id)
        passed = s.match_value >= rho
        s.phase = self._phase_after_vigilance() if passed else SearchPhase.REJECTION
        return ev.vigilance_tested(s.input_index, s.selected_id, s.match_value, rho, passed)

    def _phase_after_vigilance(self) -> Any:
        """Phase entered when the candidate passes the match test."""
        return SearchPhase.RESONANCE

    def _step_rejection(self) -> Event:
        s = self._state
        rejected_id = self._reject_selected()
        return ev.category_rejected(
            s.input_index, rejected_id, s.match_value, self._acceptance_threshold(), self._remaining()
        )

    def _step_resonance(self) -> Event:
        s = self._state
        s.phase = SearchPhase.LEARNING
        return ev.resonance(s.input_index, s.selected_id, s.match_value)

    def _step_learning(self) -> Event:
        s = self._state
        data = self._learn(self._category(s.selected_id), s.input)
        s.phase = SearchPhase.FINISHED
        return ev.weights_updated(s.input_index, s.selected_id, data)

    def _create_category(self, cluster: Optional[int] = None, label: Optional[int] = None,
                         **event_data: Any) -> Event:
        """Commit a new category for the current input and finish the input."""
        s = self._state
        new_id = len(s.categories)
        record = self._new_category(new_id, s.input)
        record.cluster, record.label = cluster, label
        s.categories.append(record)
        s.selected_id = new_id
        s.phase = SearchPhase.FINISHED
        data = {**self._creation_data(record), **event_data}
        if cluster is not None:
            data["cluster"] = cluster
        if label is not None:
            data["label"] = label
        return ev.category_created(s.input_index, new_id, data)

    # ------------------------------------------------------------------ helpers

    def _reject_selected(self) -> int:
        """Switch the candidate off for this input and go back to SELECTION; returns its id."""
        s = self._state
        rejected_id = s.selected_id
        s.rejected.append(rejected_id)
        s.selected_id = None
        s.phase = SearchPhase.SELECTION
        return rejected_id

    def _remaining(self) -> List[int]:
        """Categories not rejected for the current input."""
        rejected = self._state.rejected
        return [cid for cid in range(len(self._state.categories)) if cid not in rejected]

    def _match(self, category_id: int) -> float:
        """Match value of the current input against one category."""
        return float(self._matches(self._state.input[None, :])[0, category_id])

    def _category(self, category_id: Optional[int]) -> Any:
        if category_id is None or not 0 <= category_id < len(self._state.categories):
            raise KeyError(f"Unknown category id {category_id}")
        return self._state.categories[category_id]

    def _check_size(self, size: int) -> None:
        categories = self._state.categories
        if categories and self._input_size(categories[0]) != size:
            raise ValueError(
                f"Input dimension {size} does not match category dimension {self._input_size(categories[0])}"
            )

    def _require_parameters(self) -> Any:
        if self._parameters is None:
            raise RuntimeError("Algorithm not initialized; call initialize(parameters) first")
        return self._parameters


# ------------------------------------------------------------------ extensions


def extend(base: type, mixin: type, name: str, module: str = "art.algorithms.variants", **defaults: Any) -> type:
    """Build class `name` = `mixin` on top of the SearchART variant `base`.

    The mixin declares what it adds to the variant:

    * `parameter_fields`: {name: (type, default)}; `dataclasses.MISSING` = the
      caller must give a default.
    * `state_fields`: {name: (type, default)} added to the state.
    * `check_parameters(params)`: validation run after the base class's own.

    `defaults` overrides parameter defaults of the base or sets the mixin's.
    The parameters and state dataclasses are derived from the base's, so the
    variant needs no module or package of its own.
    """
    base_params = base.parameters_class
    known = {f.name: f.type for f in dataclasses.fields(base_params)}
    added = dict(getattr(mixin, "parameter_fields", {}))
    unknown = set(defaults) - set(known) - set(added)
    if unknown:
        raise TypeError(f"{name}: unknown parameters {sorted(unknown)}")
    fields = []
    for key, (typ, default) in added.items():
        value = defaults.get(key, default)
        if value is dataclasses.MISSING:
            raise TypeError(f"{name}: parameter {key!r} needs a default")
        fields.append((key, typ, dataclasses.field(default=value)))
    fields += [(key, known[key], dataclasses.field(default=value)) for key, value in defaults.items()
               if key not in added]

    def __post_init__(self) -> None:
        if hasattr(base_params, "__post_init__"):
            base_params.__post_init__(self)
        mixin.check_parameters(self)

    params = dataclasses.make_dataclass(
        f"{name}Parameters", fields, bases=(base_params,), frozen=True,
        namespace={"__post_init__": __post_init__},
    )
    params.__module__ = module
    state = base.state_class
    state_fields = getattr(mixin, "state_fields", {})
    if state_fields:
        state = dataclasses.make_dataclass(
            f"{name}State", [(k, t, dataclasses.field(default=d)) for k, (t, d) in state_fields.items()],
            bases=(base.state_class,),
        )
        state.__module__ = module
    doc = f"{base.__name__} extended by {mixin.__name__}.\n\n{mixin.__doc__ or ''}"
    return type(name, (mixin, base), {
        "parameters_class": params, "state_class": state, "__doc__": doc,
        "__module__": module, "__qualname__": name,
    })
