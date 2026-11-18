from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from art.execution.events import Event


@dataclass(eq=False)
class Dataset:
    """Simple in-memory dataset: an (n_samples, n_dims) float matrix."""

    data: np.ndarray
    name: str = "dataset"

    def __post_init__(self) -> None:
        arr = np.array(self.data, dtype=float, copy=True)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("Dataset must be a non-empty 2-D array")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Dataset must contain only finite values")
        self.data = arr

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_dims(self) -> int:
        return int(self.data.shape[1])

    def is_unit_range(self) -> bool:
        return bool(np.all(self.data >= 0.0) and np.all(self.data <= 1.0))

    def normalized(self) -> "Dataset":
        lo = self.data.min(axis=0)
        span = self.data.max(axis=0) - lo
        span[span == 0.0] = 1.0
        return Dataset((self.data - lo) / span, self.name)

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
                    raise ValueError(
                        f"Line {line_no}: expected {len(rows[0])} columns, got {len(values)}"
                    )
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
        points = np.vstack(
            [rng.normal(c, spread, size=(per_cluster, n_dims)) for c in centers]
        )
        points = np.clip(points, 0.0, 1.0)
        if shuffle:
            rng.shuffle(points)
        return cls(points, f"blobs ({n_clusters} clusters)")


@dataclass(frozen=True)
class CategoryView:
    id: int
    weight: np.ndarray


@dataclass(frozen=True)
class ExecutionView:
    """Immutable, algorithm-neutral snapshot of everything the panels display."""

    dataset: Optional[Dataset] = None
    status: str = "Ready"
    phase: Optional[str] = None
    n_inputs: int = 0
    current_input: Optional[int] = None
    step_number: int = 0
    categories: Tuple[CategoryView, ...] = ()
    assignments: Dict[int, int] = field(default_factory=dict)
    category_states: Dict[int, str] = field(default_factory=dict)
    input_size: int = 0
    complement_coded: bool = False
    last_event: Optional[Event] = None
    last_match: Optional[float] = None
    last_vigilance: Optional[float] = None
    last_passed: Optional[bool] = None
    selected_sample: Optional[int] = None
    selected_category: Optional[int] = None
    running: bool = False
    can_start: bool = False
    can_step: bool = False
    can_back: bool = False
    can_pause: bool = False
    can_run: bool = False
    can_reset: bool = False
    config_editable: bool = True
