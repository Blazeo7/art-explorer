from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import numpy as np

from art.execution.events import Event

if TYPE_CHECKING:
    from gui.algorithms.base import AlgorithmAdapter

_dataset_ids = itertools.count(1)


@dataclass(frozen=True, eq=False)
class Dataset:
    """Immutable in-memory dataset: an (n_samples, n_dims) float matrix.

    `uid` identifies where the dataset came from (a file, a generator run, an
    empty canvas). Point edits keep the uid, so views can tell an edit from a
    completely new dataset.
    """

    data: np.ndarray
    name: str = "dataset"
    uid: int = field(default_factory=lambda: next(_dataset_ids))

    def __post_init__(self) -> None:
        arr = np.array(self.data, dtype=float, copy=True)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError("Dataset must be a 2-D array with at least one column")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Dataset must contain only finite values")
        arr.setflags(write=False)
        object.__setattr__(self, "data", arr)

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_dims(self) -> int:
        return int(self.data.shape[1])

    def is_unit_range(self) -> bool:
        return bool(np.all(self.data >= 0.0) and np.all(self.data <= 1.0))

    def normalized(self) -> "Dataset":
        if self.n_samples == 0:
            return self
        lo = self.data.min(axis=0)
        span = self.data.max(axis=0) - lo
        span[span == 0.0] = 1.0
        return Dataset((self.data - lo) / span, self.name)

    def with_point(self, point: Sequence[float]) -> "Dataset":
        row = np.asarray(point, dtype=float).reshape(1, -1)
        if row.shape[1] != self.n_dims:
            raise ValueError(f"Point has {row.shape[1]} values, dataset has {self.n_dims} dimensions")
        return replace(self, data=np.vstack([self.data, row]))

    def without_point(self, index: int) -> "Dataset":
        if not 0 <= index < self.n_samples:
            raise IndexError(f"Point index {index} out of range")
        return replace(self, data=np.delete(self.data, index, axis=0))

    def with_moved(self, index: int, to: int) -> "Dataset":
        """The same points with point `index` moved to position `to` (the presentation order)."""
        if not (0 <= index < self.n_samples and 0 <= to < self.n_samples):
            raise IndexError(f"Point index {index} or target {to} out of range")
        order = list(range(self.n_samples))
        order.insert(to, order.pop(index))
        return replace(self, data=self.data[order])

    @classmethod
    def empty(cls, n_dims: int = 2) -> "Dataset":
        return cls(np.empty((0, n_dims)), "empty canvas")

    @classmethod
    def from_file(cls, path: str) -> "Dataset":
        name = os.path.basename(path)
        if path.lower().endswith(".npy"):
            return cls(np.load(path), name)

        rows = []
        with open(path, "r", encoding="utf-8-sig") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p for p in re.split(r"[,;\t ]+", line) if p]
                try:
                    values = [float(p) for p in parts]
                except ValueError:
                    if not rows:
                        continue
                    raise ValueError(f"Line {line_no}: non-numeric value")
                if rows and len(values) != len(rows[0]):
                    raise ValueError(f"Line {line_no}: expected {len(rows[0])} columns, got {len(values)}")
                rows.append(values)
        if not rows:
            raise ValueError("No numeric rows found in file")
        return cls(np.array(rows, dtype=float), name)

    @classmethod
    def generate_blobs(
        cls,
        n_clusters: int = 3,
        per_cluster: int = 20,
        n_dims: int = 2,
        spread: float = 0.05,
        seed: Optional[int] = None,
        shuffle: bool = True,
    ) -> "Dataset":
        rng = np.random.default_rng(seed)
        centers = rng.uniform(0.15, 0.85, size=(n_clusters, n_dims))
        points = np.vstack([rng.normal(c, spread, size=(per_cluster, n_dims)) for c in centers])
        points = np.clip(points, 0.0, 1.0)
        if shuffle:
            rng.shuffle(points)
        return cls(points, f"blobs ({n_clusters} clusters)")


@dataclass(frozen=True)
class CategoryShape:
    """Region a category covers in input space: an axis-aligned box, a hypersphere or an
    axis-aligned ellipsoid."""

    kind: str  # "box" | "sphere" | "ellipse"
    lower: np.ndarray  # bounding box
    upper: np.ndarray
    center: Optional[np.ndarray] = None  # spheres and ellipses
    radius: float = 0.0  # spheres
    radii: Optional[np.ndarray] = None  # ellipses: semi-axis per dimension

    @classmethod
    def box(cls, lower: np.ndarray, upper: np.ndarray) -> "CategoryShape":
        return cls("box", np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))

    @classmethod
    def sphere(cls, center: np.ndarray, radius: float) -> "CategoryShape":
        center = np.asarray(center, dtype=float)
        return cls("sphere", center - radius, center + radius, center, float(radius))

    @classmethod
    def ellipse(cls, center: np.ndarray, radii: np.ndarray) -> "CategoryShape":
        center = np.asarray(center, dtype=float)
        radii = np.asarray(radii, dtype=float)
        return cls("ellipse", center - radii, center + radii, center, radii=radii)

    def contains(self, point: Sequence[float], axes: Sequence[int]) -> bool:
        """Whether the projection of the shape onto `axes` contains `point` (given in those axes)."""
        p = np.asarray(point, dtype=float)
        idx = list(axes)
        eps = 1e-9
        if self.kind == "sphere":
            return float(np.linalg.norm(p - self.center[idx])) <= self.radius + eps
        if self.kind == "ellipse":
            radii = np.maximum(self.radii[idx], eps)
            return float(np.sum(((p - self.center[idx]) / radii) ** 2)) <= 1.0 + eps
        return bool(np.all(self.lower[idx] - eps <= p) and np.all(p <= self.upper[idx] + eps))

    @property
    def midpoint(self) -> np.ndarray:
        """Centre of the category: sphere/ellipse centre, or the middle of the box."""
        if self.center is not None:
            return self.center
        return (self.lower + self.upper) / 2.0

    def area(self, axes: Sequence[int]) -> float:
        idx = list(axes)
        if self.kind == "sphere":
            return float(np.pi * self.radius ** 2) if len(idx) > 1 else 2.0 * self.radius
        if self.kind == "ellipse":
            return float(np.pi * np.prod(self.radii[idx])) if len(idx) > 1 else 2.0 * float(self.radii[idx[0]])
        return float(np.prod(self.upper[idx] - self.lower[idx]))


@dataclass(frozen=True)
class Probe:
    """Choice and match of one category for an arbitrary location (the plot's right-drag probe)."""

    category_id: int
    point: Tuple[float, ...]
    choice: float
    match: float
    rank: int                   # 1 = this category would be tried first
    n_categories: int
    vigilance: float            # ρ (ρ_ub for dual vigilance)
    lower_vigilance: Optional[float] = None

    @property
    def verdict(self) -> str:
        """learn | join (dual vigilance: new category in the cluster) | reject."""
        if self.match >= self.vigilance:
            return "learn"
        if self.lower_vigilance is not None and self.match >= self.lower_vigilance:
            return "join"
        return "reject"


@dataclass(frozen=True)
class CategoryView:
    id: int
    weight: np.ndarray
    n_points: int = 0
    shape: Optional[CategoryShape] = None
    cluster: Optional[int] = None  # set by algorithms that group categories into clusters
    reach: Optional[CategoryShape] = None  # where an input still joins the category's cluster (lower vigilance)


def cluster_name(cluster: int) -> str:
    """Letters for clusters (A, B, …, Z, AA, AB, …) so they are not confused with category numbers."""
    name = ""
    n = cluster + 1
    while n:
        n, r = divmod(n - 1, 26)
        name = chr(ord("A") + r) + name
    return name


@dataclass
class InputRecord:
    """Where one sample's processing lies in the recorded history."""

    start_step: int
    end_step: Optional[int] = None  # step that assigned the sample to a category
    category: Optional[int] = None


@dataclass(frozen=True)
class ExecutionView:
    """Immutable snapshot of everything the panels display.

    `events` holds every recorded event (also those after `position`, which can
    be replayed); `current_events` the events of the sample being processed at
    `position`. `status` is one of: empty, ready, running, paused, completed.
    """

    algorithm: "AlgorithmAdapter"
    dataset: Dataset
    parameter_values: Dict[str, Any] = field(default_factory=dict)
    status: str = "ready"
    position: int = 0
    latest_step: int = 0
    n_inputs: int = 0
    processed: int = 0
    current_input: Optional[int] = None
    last_event: Optional[Event] = None
    events: Tuple[Event, ...] = ()
    current_events: Tuple[Event, ...] = ()
    categories: Tuple[CategoryView, ...] = ()
    assignments: Dict[int, int] = field(default_factory=dict)
    category_states: Dict[int, str] = field(default_factory=dict)
    category_notes: Dict[int, str] = field(default_factory=dict)
    input_vector: Optional[np.ndarray] = None
    input_labels: Tuple[str, ...] = ()
    regions: Optional[np.ndarray] = None  # category id per cell (-1 = none), cells span region_rect
    region_learns: Optional[np.ndarray] = None  # per cell: the category learns (else only joins its cluster)
    region_rect: Optional[Tuple[float, float, float, float]] = None  # x0, x1, y0, y1
    unbounded: bool = False  # raw coordinates instead of the unit box [0, 1]
    show_regions: bool = False
    selected_sample: Optional[int] = None
    selected_record: Optional[InputRecord] = None
    selected_events: Tuple[Event, ...] = ()
    selected_category: Optional[int] = None
    cluster_of: Dict[int, int] = field(default_factory=dict)  # category id → cluster, only when clustered
    running: bool = False
    can_play: bool = False
    can_step: bool = False
    can_back: bool = False
    can_reset: bool = False
    can_add_points: bool = True

    @property
    def has_clusters(self) -> bool:
        return bool(self.cluster_of)

    def color_index(self, category_id: int) -> int:
        """Palette index for a category: its cluster when the algorithm clusters categories, else its id."""
        return self.cluster_of.get(category_id, category_id)

    def category_name(self, category_id: int) -> str:
        """'C3', or 'C3 (cluster A)' for clustered algorithms."""
        cluster = self.cluster_of.get(category_id)
        return f"C{category_id}" if cluster is None else f"C{category_id} (cluster {cluster_name(cluster)})"
