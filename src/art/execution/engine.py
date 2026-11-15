from __future__ import annotations

import copy
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

from art.core.vector import as_vector
from art.execution.events import Event
from art.execution.history import ExecutionHistory
from art.execution.state import ExecutionState, ExecutionStatus

if TYPE_CHECKING:
    from art.algorithms.base import BaseART

EventCallback = Callable[[Event], None]


class ExecutionEngine:
    def __init__(self, algorithm: "BaseART") -> None:
        self._algorithm = algorithm
        self._dataset: list[Any] = []
        self._history = ExecutionHistory()
        self._state = ExecutionState()
        self._pause_requested = threading.Event()

    # --------------------------------------------------------------- properties

    @property
    def algorithm(self) -> "BaseART":
        return self._algorithm

    @property
    def state(self) -> ExecutionState:
        return self._state

    @property
    def history(self) -> ExecutionHistory:
        return self._history

    @property
    def events(self) -> list[Event]:
        return self._history.events

    # ------------------------------------------------------------------ control

    def start(self, dataset: Iterable[Any]) -> None:
        data = [as_vector(x, "dataset sample") for x in dataset]
        if not data:
            raise ValueError("dataset must contain at least one sample")
        self._dataset = data
        self._begin()

    def step(self) -> Optional[Event]:
        if self._state.status == ExecutionStatus.IDLE:
            raise RuntimeError("Engine not started; call start(dataset) first")
        if self._state.status == ExecutionStatus.COMPLETED:
            return None

        alg = self._algorithm
        if alg.is_finished():
            next_index = self._state.input_index + 1
            if next_index >= len(self._dataset):
                self._state.status = ExecutionStatus.COMPLETED
                return None
            alg.start_input(self._dataset[next_index])
            self._state.input_index = next_index

        step_number = self._state.step_number + 1
        event = alg.step().with_step(step_number)

        self._state.step_number = step_number
        self._state.phase = alg.phase
        self._state.algorithm_state = alg.get_state()
        self._state.last_event = event
        if alg.is_finished() and self._state.input_index == len(self._dataset) - 1:
            self._state.status = ExecutionStatus.COMPLETED
        else:
            self._state.status = ExecutionStatus.RUNNING
        self._history.record(self._state)
        return event

    def run_until_input_complete(self, on_event: Optional[EventCallback] = None) -> list[Event]:
        return self._run(stop_at_input_end=True, on_event=on_event)

    def run_to_completion(self, on_event: Optional[EventCallback] = None) -> list[Event]:
        return self._run(stop_at_input_end=False, on_event=on_event)

    def pause(self) -> None:
        self._pause_requested.set()
        if self._state.status in (ExecutionStatus.READY, ExecutionStatus.RUNNING):
            self._state.status = ExecutionStatus.PAUSED

    def reset(self) -> None:
        self._pause_requested.clear()
        if self._dataset:
            self._begin()
        else:
            self._algorithm.reset()
            self._history.clear()
            self._state = ExecutionState()

    def step_back(self) -> Optional[Event]:
        """Revert the last transition. Returns the event that was reverted."""
        if len(self._history) <= 1:
            return None
        reverted = self._history.pop()
        previous = self._history.latest
        self._algorithm.restore_state(previous.algorithm_state)
        self._state = copy.deepcopy(previous.execution_state)
        self._state.status = (
            ExecutionStatus.PAUSED if self._state.step_number > 0 else ExecutionStatus.READY
        )
        return reverted.event

    # ---------------------------------------------------------------- internals

    def _begin(self) -> None:
        self._algorithm.reset()
        self._history.clear()
        self._state = ExecutionState(
            status=ExecutionStatus.READY,
            input_index=-1,
            phase=self._algorithm.phase,
            algorithm_state=self._algorithm.get_state(),
            last_event=None,
            step_number=0,
        )
        self._history.record(self._state)

    def _run(self, stop_at_input_end: bool, on_event: Optional[EventCallback]) -> list[Event]:
        self._pause_requested.clear()
        produced: list[Event] = []
        while not self._pause_requested.is_set():
            event = self.step()
            if event is None:
                break
            produced.append(event)
            if on_event is not None:
                on_event(event)
            if stop_at_input_end and self._algorithm.is_finished():
                break
        if self._pause_requested.is_set() and self._state.status == ExecutionStatus.RUNNING:
            self._state.status = ExecutionStatus.PAUSED
        return produced
