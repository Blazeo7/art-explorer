from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from art.execution.events import Event


class BaseART(ABC):
    """Common interface implemented by every ART algorithm."""

    @abstractmethod
    def initialize(self, parameters: Any) -> None:
        """Configure the algorithm and clear any learned state."""

    @abstractmethod
    def start_input(self, input_vector: Any) -> None:
        """Begin processing a new input pattern."""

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
