from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, List, Optional

from art.execution.events import Event
from art.execution.state import ExecutionState


@dataclass
class Snapshot:
    """Full execution state (including algorithm state) after one transition."""

    execution_state: ExecutionState

    @property
    def algorithm_state(self) -> Any:
        return self.execution_state.algorithm_state

    @property
    def event(self) -> Optional[Event]:
        return self.execution_state.last_event

    @property
    def step_number(self) -> int:
        return self.execution_state.step_number


class ExecutionHistory:
    """Snapshot 0 is the initial state; snapshot n is the state after step n."""

    def __init__(self) -> None:
        self._snapshots: List[Snapshot] = []

    def record(self, execution_state: ExecutionState) -> Snapshot:
        snapshot = Snapshot(copy.deepcopy(execution_state))
        self._snapshots.append(snapshot)
        return snapshot

    def get(self, index: int) -> Snapshot:
        return self._snapshots[index]

    @property
    def latest(self) -> Optional[Snapshot]:
        return self._snapshots[-1] if self._snapshots else None

    def pop(self) -> Snapshot:
        return self._snapshots.pop()

    def restore(self, index: int) -> Snapshot:
        """Discard all snapshots after `index` and return the snapshot at `index`."""
        if index < 0:
            index += len(self._snapshots)
        if not 0 <= index < len(self._snapshots):
            raise IndexError("Snapshot index out of range")
        del self._snapshots[index + 1 :]
        return self._snapshots[index]

    def clear(self) -> None:
        self._snapshots.clear()

    @property
    def snapshots(self) -> List[Snapshot]:
        return list(self._snapshots)

    @property
    def events(self) -> List[Event]:
        return [s.event for s in self._snapshots if s.event is not None]

    def __len__(self) -> int:
        return len(self._snapshots)
