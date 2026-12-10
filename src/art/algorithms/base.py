from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, List, Optional

import numpy as np

from art.core.category import Category
from art.execution.events import Event


class BaseART(ABC):
    """Common interface implemented by every ART algorithm."""

    @abstractmethod
    def initialize(self, parameters: Any) -> None:
        """Configure the algorithm and clear any learned state."""

    @abstractmethod
    def start_input(self, input_vector: Any, label: Optional[int] = None) -> None:
        """Begin processing a new input pattern.

        `label` is the input's class for supervised algorithms (None = unlabeled);
        unsupervised algorithms ignore it.
        """

    @abstractmethod
    def step(self) -> Event:
        """Perform exactly one transition and return an event describing it."""

    @abstractmethod
    def get_state(self) -> Any:
        """Return an independent snapshot of the full algorithm state."""

    @abstractmethod
    def restore_state(self, state: Any) -> None:
        """Restore a snapshot previously returned by get_state()."""

    @abstractmethod
    def is_finished(self) -> bool:
        """True when no input is currently being processed."""

    @abstractmethod
    def reset(self) -> None:
        """Forget all learned knowledge and current input, keeping parameters."""

    @property
    @abstractmethod
    def phase(self) -> str:
        """Name of the current algorithm phase."""

    # ------------------------------------------------------- optional features

    @property
    def parameters(self) -> Any:
        """The parameters passed to initialize(), or None."""
        return None

    @property
    def categories(self) -> List[Category]:
        """Copies of the committed categories, in creation order."""
        return []

    def predict(self, inputs: Any) -> np.ndarray:
        """Classify inputs without learning.

        Takes an (n, d) array of raw inputs and returns an int array of length n
        holding the id of the category each input would resonate with, or -1 when
        no committed category would accept it (a new category would be created).
        Must not change the algorithm state.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support prediction")

    def classify(self, inputs: Any) -> tuple[np.ndarray, np.ndarray]:
        """Like predict(), plus the winner's match value (NaN where no category accepts the input)."""
        raise NotImplementedError(f"{type(self).__name__} does not support prediction")

    def evaluate(self, inputs: Any) -> tuple[np.ndarray, np.ndarray]:
        """(choices, matches): (n, n_categories) arrays of every category's choice and match value
        for raw inputs, without learning. Must not change the algorithm state."""
        raise NotImplementedError(f"{type(self).__name__} does not expose its choice and match functions")
