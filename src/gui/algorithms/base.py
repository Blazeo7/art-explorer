from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from art.algorithms.base import BaseART
from art.execution.events import Event

if TYPE_CHECKING:
    from gui.models import CategoryShape


@dataclass(frozen=True)
class ParameterSpec:
    """Describes one algorithm parameter so the GUI can build an editor for it."""

    key: str
    label: str
    symbol: str = ""
    hint: str = ""
    kind: str = "float"  # "float" or "bool"
    default: Any = 0.0
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.01
    decimals: int = 2
    slider: bool = True
    log: bool = False  # slider moves along log10(value), so every decade gets the same travel (minimum > 0)
    special_text: str = ""  # shown instead of the minimum value, e.g. "auto"
    unbounded_only: bool = False  # only meaningful (and shown) when the input space is unbounded


@dataclass(frozen=True)
class PhaseSpec:
    """One stage of the algorithm, shown in the phase strip."""

    key: str
    label: str
    hint: str
    tone: str = "active"  # active | rejected | resonant


@dataclass(frozen=True)
class StoryLine:
    """One line of a sample's decision story (shown in the point inspector)."""

    text: str
    tone: str = "neutral"  # neutral | active | rejected | resonant
    step: Optional[int] = None


def format_point(values, n_dims: int, limit: int = 3, decimals: int = 3) -> str:
    """'(0.312, 0.799)' with at most `limit` coordinates."""
    shown = ", ".join(f"{float(v):.{decimals}f}" for v in list(values)[:limit])
    return f"({shown}{', …' if n_dims > limit else ''})"


class AlgorithmAdapter(ABC):
    """Everything the GUI needs to know about one ART algorithm.

    The controller and panels are algorithm-neutral; they ask the adapter how
    to create the algorithm, which parameters it has, and how to explain its
    events. The adapters offered are built from `catalog.yaml` (see
    `gui.algorithms.catalog`), which sets the descriptive attributes below.
    """

    key: str = ""
    name: str = ""
    family: str = ""       # tab the algorithm lives under ("Fuzzy ART"); its variants differ by `mode`
    family_key: str = ""   # "fuzzy_art"
    mode: str = "art"      # art | dual_vigilance | artmap
    mode_spec: Any = None  # the mode selector's label, icon and tooltip (catalog.ModeSpec)
    supervised: bool = False  # learns from class labels (ARTMAP)
    icon: str = ""         # icon of the family's tab (see gui.widgets.icons)
    region_noun: str = "region"  # what one category looks like: box, circle, ellipse
    summary: str = ""
    explanation_html: str = ""
    algorithm_class: Optional[type] = None  # the art.algorithms class run (with a `parameters_class`)
    parameters: Tuple[ParameterSpec, ...] = ()
    phases: Tuple[PhaseSpec, ...] = ()

    # ------------------------------------------------------------- creation

    def create(self) -> BaseART:
        """Return a new, uninitialized algorithm instance."""
        return self.algorithm_class()

    def build_parameters(self, values: Mapping[str, Any], unbounded: bool = False) -> Any:
        """Turn editor values into the algorithm's parameter object (may raise ValueError).

        `unbounded` is True when inputs are raw coordinates rather than points of the unit box;
        algorithms that need [0, 1] must then map their inputs themselves (e.g. a sigmoid), so
        editors marked `unbounded_only` are left out otherwise. An editor with `special_text`
        passes None when it is at its minimum ("auto").
        """
        merged = {**self.default_values(), **values}
        kwargs: Dict[str, Any] = {}
        for spec in self.parameters:
            if spec.unbounded_only and not unbounded:
                continue
            value = merged[spec.key]
            if spec.kind == "bool":
                kwargs[spec.key] = bool(value)
            elif spec.special_text and float(value) <= spec.minimum:
                kwargs[spec.key] = None
            else:
                kwargs[spec.key] = float(value)
        return self.algorithm_class.parameters_class(**kwargs)

    def default_values(self) -> Dict[str, Any]:
        return {p.key: p.default for p in self.parameters}

    def normalize_values(self, values: Mapping[str, Any]) -> Dict[str, Any]:
        """Fix up editor values before they are applied (e.g. keep dependent parameters consistent)."""
        return dict(values)

    # ---------------------------------------------------------- event meaning

    @abstractmethod
    def assignment(self, event: Event) -> Optional[int]:
        """Category the event's input was finally assigned to, if this event decides it."""

    @abstractmethod
    def event_phase(self, event: Event) -> Optional[str]:
        """Key of the PhaseSpec the event belongs to."""

    @abstractmethod
    def describe_event(self, event: Event) -> str:
        """One plain-language sentence about the event."""

    def event_details(self, event: Event) -> str:
        """Technical details (tooltip)."""
        extra = "\n".join(f"{k} = {v}" for k, v in event.data.items())
        return f"{event.type_name}\n{extra}" if extra else event.type_name

    def event_tone(self, event: Event) -> str:
        phase = self.event_phase(event)
        for spec in self.phases:
            if spec.key == phase:
                return spec.tone
        return "neutral"

    @abstractmethod
    def category_states(self, events: Sequence[Event]) -> Dict[int, str]:
        """State of each category (active/rejected/resonant) given the events of the current input."""

    def category_notes(self, events: Sequence[Event]) -> Dict[int, str]:
        """Short per-category annotations (e.g. choice values) for the current input."""
        return {}

    @abstractmethod
    def decision_story(self, events: Sequence[Event]) -> List[StoryLine]:
        """Plain-language explanation of how one input was classified."""

    def match_value(self, events: Sequence[Event]) -> Optional[float]:
        """Match value of the category that finally accepted the input."""
        return None

    # -------------------------------------------------------------- geometry

    def category_shape(self, weight: np.ndarray, n_dims: int, parameters: Any) -> Optional["CategoryShape"]:
        """Region a category covers in input space (box or sphere), if it has one."""
        return None

    def match_region(self, weight: np.ndarray, n_dims: int, parameters: Any,
                     threshold: float) -> Optional["CategoryShape"]:
        """Region where a category's match value reaches `threshold`, if it has a simple shape."""
        return None

    def reach_shape(self, weight: np.ndarray, n_dims: int, parameters: Any) -> Optional["CategoryShape"]:
        """Wider region where an input only passes the lower vigilance and joins the category's cluster
        (dual vigilance variants whose reach has a simple shape)."""
        return None

    def input_vector(self, x: np.ndarray, parameters: Any) -> np.ndarray:
        """Vector presented to the input layer for a raw sample."""
        return np.asarray(x, dtype=float)

    def input_labels(self, n_dims: int, parameters: Any) -> List[str]:
        return [f"x{i + 1}" for i in range(n_dims)]

    def category_details(self, category, n_dims: int) -> List[Tuple[str, str]]:
        """(caption, value) rows describing a category for the inspector card (points/cluster are added by the GUI)."""
        if category.shape is None:
            return []
        return [("Centre", format_point(category.shape.midpoint, n_dims))]

    def describe_category(self, category, n_dims: int) -> str:
        return f"C{category.id} · {category.n_points} points"
