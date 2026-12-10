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

UNLABELED = -1
LABEL_HEADERS = ("label", "class", "target")
_MISSING_LABELS = ("", "?", "-", "-1", "nan", "none", "null")

SHAPES = {
    "blobs": "Blobs",
    "moons": "Two moons",
    "rings": "Rings",
    "checkerboard": "Checkerboard",
}


@dataclass(frozen=True, eq=False)
class Dataset:
    """Immutable in-memory dataset: an (n_samples, n_dims) float matrix and a class label per sample.

    `labels` holds a class (0, 1, …) per sample, or UNLABELED (-1); supervised
    algorithms (ARTMAP) learn from labeled samples and only classify the
    others. `uid` identifies where the dataset came from (a file, a generator
    run, an empty canvas). Point edits keep the uid, so views can tell an edit
    from a completely new dataset.
    """

    data: np.ndarray
    name: str = "dataset"
    uid: int = field(default_factory=lambda: next(_dataset_ids))
    labels: Optional[np.ndarray] = None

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
        if self.labels is None:
            labels = np.full(arr.shape[0], UNLABELED, dtype=int)
        else:
            labels = np.array(self.labels, dtype=int, copy=True).reshape(-1)
            if labels.shape[0] != arr.shape[0]:
                raise ValueError(f"Got {labels.shape[0]} labels for {arr.shape[0]} samples")
            labels[labels < 0] = UNLABELED
        labels.setflags(write=False)
        object.__setattr__(self, "labels", labels)

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_dims(self) -> int:
        return int(self.data.shape[1])

    @property
    def has_labels(self) -> bool:
        return bool(np.any(self.labels >= 0))

    @property
    def classes(self) -> Tuple[int, ...]:
        """The distinct class labels, ascending."""
        return tuple(int(c) for c in np.unique(self.labels[self.labels >= 0]))

    def label_of(self, index: int) -> Optional[int]:
        label = int(self.labels[index])
        return None if label < 0 else label

    def is_unit_range(self) -> bool:
        return bool(np.all(self.data >= 0.0) and np.all(self.data <= 1.0))

    def normalized(self) -> "Dataset":
        if self.n_samples == 0:
            return self
        lo = self.data.min(axis=0)
        span = self.data.max(axis=0) - lo
        span[span == 0.0] = 1.0
        return Dataset((self.data - lo) / span, self.name, labels=self.labels)

    def with_point(self, point: Sequence[float], label: Optional[int] = None) -> "Dataset":
        row = np.asarray(point, dtype=float).reshape(1, -1)
        if row.shape[1] != self.n_dims:
            raise ValueError(f"Point has {row.shape[1]} values, dataset has {self.n_dims} dimensions")
        tag = UNLABELED if label is None else int(label)
        return replace(self, data=np.vstack([self.data, row]), labels=np.append(self.labels, tag))

    def without_point(self, index: int) -> "Dataset":
        if not 0 <= index < self.n_samples:
            raise IndexError(f"Point index {index} out of range")
        return replace(self, data=np.delete(self.data, index, axis=0), labels=np.delete(self.labels, index))

    def with_moved(self, index: int, to: int) -> "Dataset":
        """The same points with point `index` moved to position `to` (the presentation order)."""
        if not (0 <= index < self.n_samples and 0 <= to < self.n_samples):
            raise IndexError(f"Point index {index} or target {to} out of range")
        order = list(range(self.n_samples))
        order.insert(to, order.pop(index))
        return replace(self, data=self.data[order], labels=self.labels[order])

    @classmethod
    def empty(cls, n_dims: int = 2) -> "Dataset":
        return cls(np.empty((0, n_dims)), "empty canvas")

    @classmethod
    def from_file(cls, path: str) -> "Dataset":
        """Read a .npy matrix or a delimited text file.

        In a text file a header row is optional. The class labels are taken from
        a column headed label, class or target, or else from a last column
        that is not numeric. Labels that are non-negative integers are kept;
        other values are numbered in order of appearance. Empty, "?" and -1
        mean unlabeled.
        """
        name = os.path.basename(path)
        if path.lower().endswith(".npy"):
            return cls(np.load(path), name)

        rows: list = []
        label_col: Optional[int] = None
        with open(path, "r", encoding="utf-8-sig") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p for p in re.split(r"[,;\t ]+", line) if p]
                if not rows and (len(parts) == 1 or not _all_numeric(parts[:-1])) and not _all_numeric(parts):
                    # header: text before the last column; it may name the label column
                    header = [p.strip("\"'").lower() for p in parts]
                    if label_col is None:
                        label_col = next((i for i, h in enumerate(header) if h in LABEL_HEADERS), None)
                    continue
                if not rows and label_col is None and not _all_numeric(parts):
                    label_col = len(parts) - 1  # the first data row ends with text: the class
                if rows and len(parts) != len(rows[0]):
                    raise ValueError(f"Line {line_no}: expected {len(rows[0])} columns, got {len(parts)}")
                if not _all_numeric([p for i, p in enumerate(parts) if i != label_col]):
                    raise ValueError(f"Line {line_no}: non-numeric value")
                rows.append(parts)
        if not rows:
            raise ValueError("No numeric rows found in file")
        if label_col is None:
            return cls(np.array(rows, dtype=float), name)
        if label_col >= len(rows[0]):
            raise ValueError(f"Label column {label_col + 1} is missing")
        data = [[float(p) for i, p in enumerate(r) if i != label_col] for r in rows]
        return cls(np.array(data, dtype=float), name, labels=_parse_labels([r[label_col] for r in rows]))

    @classmethod
    def generate(
        cls,
        shape: str = "blobs",
        n_clusters: int = 3,
        per_cluster: int = 20,
        n_dims: int = 2,
        spread: float = 0.05,
        seed: Optional[int] = None,
        shuffle: bool = True,
    ) -> "Dataset":
        """A labeled test dataset in [0, 1]^d; every class gets `per_cluster` points.

        * blobs: `n_clusters` Gaussian blobs (any dimension), one class each;
        * moons: two interleaving half circles, classes 0 and 1;
        * rings: `n_clusters` concentric rings, one class each;
        * checkerboard: an `n_clusters` × `n_clusters` board of two classes (2 = XOR).

        `spread` is the noise added to every point. Shapes other than blobs are 2-D.
        """
        rng = np.random.default_rng(seed)
        if shape == "blobs":
            centers = rng.uniform(0.15, 0.85, size=(n_clusters, n_dims))
            parts = [rng.normal(c, spread, size=(per_cluster, n_dims)) for c in centers]
            name = f"blobs ({n_clusters} clusters)"
        elif shape == "moons":
            parts = []
            for k in range(2):
                t = rng.uniform(0.0, np.pi, per_cluster)
                x = np.cos(t) if k == 0 else 1.0 - np.cos(t)
                y = np.sin(t) if k == 0 else 0.5 - np.sin(t)
                moon = np.column_stack([x, y]) * np.array([0.3, 0.45]) + np.array([0.35, 0.39])
                parts.append(moon + rng.normal(0.0, spread, moon.shape))
            name = "two moons"
        elif shape == "rings":
            parts = []
            for k in range(n_clusters):
                radius = 0.42 * (k + 1) / n_clusters
                t = rng.uniform(0.0, 2.0 * np.pi, per_cluster)
                ring = 0.5 + radius * np.column_stack([np.cos(t), np.sin(t)])
                parts.append(ring + rng.normal(0.0, spread, ring.shape))
            name = f"rings ({n_clusters})"
        elif shape == "checkerboard":
            tiles = max(2, n_clusters)
            points = rng.uniform(0.0, 1.0, size=(2 * per_cluster * 4, 2))
            cell = np.minimum((points * tiles).astype(int), tiles - 1)
            label = (cell[:, 0] + cell[:, 1]) % 2
            parts = [(points[label == k] + rng.normal(0.0, spread, (int(np.sum(label == k)), 2)))[:per_cluster]
                     for k in range(2)]
            name = f"checkerboard ({tiles}×{tiles})"
        else:
            raise ValueError(f"Unknown dataset shape {shape!r}")
        points = np.clip(np.vstack(parts), 0.0, 1.0)
        labels = np.concatenate([np.full(len(part), k) for k, part in enumerate(parts)])
        if shuffle:
            order = rng.permutation(len(points))
            points, labels = points[order], labels[order]
        return cls(points, name, labels=labels)

    @classmethod
    def generate_blobs(cls, n_clusters: int = 3, per_cluster: int = 20, n_dims: int = 2, spread: float = 0.05,
                       seed: Optional[int] = None, shuffle: bool = True) -> "Dataset":
        return cls.generate("blobs", n_clusters, per_cluster, n_dims, spread, seed, shuffle)


def _all_numeric(parts: Sequence[str]) -> bool:
    try:
        [float(p) for p in parts]
    except ValueError:
        return False
    return True


def _parse_labels(tokens: Sequence[str]) -> np.ndarray:
    """Class per token: non-negative integers as given, other values numbered by first appearance."""
    cleaned = [t.strip().strip("\"'") for t in tokens]
    present = [t for t in cleaned if t.lower() not in _MISSING_LABELS]
    if all(t.isdigit() or (_all_numeric([t]) and float(t).is_integer() and float(t) >= 0) for t in present):
        return np.array([UNLABELED if t.lower() in _MISSING_LABELS else int(float(t)) for t in cleaned])
    numbering: Dict[str, int] = {}
    for t in present:
        numbering.setdefault(t, len(numbering))
    return np.array([numbering.get(t, UNLABELED) for t in cleaned])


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
    vigilance: float            # ρ (ρ_ub for dual vigilance, ρ̄ for ARTMAP)
    lower_vigilance: Optional[float] = None
    label: Optional[int] = None  # the category's class (supervised algorithms)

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
    label: Optional[int] = None  # class the category maps to (supervised algorithms)


def class_name(label: Optional[int]) -> str:
    """'class 2' ('no class' for None)."""
    return "no class" if label is None else f"class {label}"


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
    class_of: Dict[int, int] = field(default_factory=dict)  # category id → class, only when supervised
    supervised: bool = False  # the algorithm learns from class labels; categories are coloured by class
    add_label: Optional[int] = None  # class of points added by clicking (None = unlabeled)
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
        """Palette index for a category: its cluster or class when the algorithm has them, else its id."""
        if category_id in self.cluster_of:
            return self.cluster_of[category_id]
        return self.class_of.get(category_id, category_id)

    def category_name(self, category_id: int) -> str:
        """'C3', 'C3 (cluster A)' for clustered and 'C3 (class 2)' for supervised algorithms."""
        if category_id in self.cluster_of:
            return f"C{category_id} (cluster {cluster_name(self.cluster_of[category_id])})"
        if category_id in self.class_of:
            return f"C{category_id} ({class_name(self.class_of[category_id])})"
        return f"C{category_id}"

    def sample_label(self, index: int) -> Optional[int]:
        """The sample's true class, if it has one."""
        return self.dataset.label_of(index) if 0 <= index < self.dataset.n_samples else None

    def predicted_label(self, index: int) -> Optional[int]:
        """Class of the category a sample is assigned to (supervised algorithms)."""
        category = self.assignments.get(index)
        return None if category is None else self.class_of.get(category)
