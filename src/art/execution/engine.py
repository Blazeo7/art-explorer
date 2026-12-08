from __future__ import annotations

import copy
import threading
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

import numpy as np

from art.core.vector import as_vector
from art.execution.events import Event
from art.execution.history import ExecutionHistory
from art.execution.state import ExecutionState, ExecutionStatus

if TYPE_CHECKING:
    from art.algorithms.base import BaseART

EventCallback = Callable[[Event], None]


class ExecutionEngine:
    """Drives any BaseART over a dataset one transition at a time.

    Every transition is recorded in the history. The engine has a *position*
    (the step currently shown); moving it backwards with step_back() or seek()
    does not discard the recorded future, and step() replays recorded steps
    before computing new ones. Samples can be appended at any time; removing a
    sample discards only the part of the history that depends on it.

    Samples may carry a class label (None = unlabeled), which is passed to the
    algorithm's start_input(); unsupervised algorithms ignore it.
    """

    def __init__(self, algorithm: "BaseART") -> None:
        self._algorithm = algorithm
        self._dataset: list[np.ndarray] = []
        self._labels: list[Optional[int]] = []
        self._history = ExecutionHistory()
        self._state = ExecutionState()
        self._position = 0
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
        """Events up to the current position."""
        return [self._history.get(i).event for i in range(1, self._position + 1)]

    @property
    def dataset(self) -> list[np.ndarray]:
        return [x.copy() for x in self._dataset]

    @property
    def labels(self) -> list[Optional[int]]:
        """Class label of each sample (None = unlabeled)."""
        return list(self._labels)

    @property
    def n_samples(self) -> int:
        return len(self._dataset)

    @property
    def position(self) -> int:
        """Step number currently shown (0 = initial state)."""
        return self._position

    @property
    def latest_step(self) -> int:
        """Highest recorded step number."""
        return max(0, len(self._history) - 1)

    @property
    def inputs_completed(self) -> int:
        """Number of samples fully processed at the current position."""
        index = self._state.input_index
        if index < 0:
            return 0
        return index + (1 if self._algorithm.is_finished() else 0)

    # ------------------------------------------------------------------ control

    def start(self, dataset: Iterable[Any], labels: Optional[Iterable[Optional[int]]] = None) -> None:
        data = [as_vector(x, "dataset sample") for x in dataset]
        if any(x.shape != data[0].shape for x in data):
            raise ValueError("all dataset samples must have the same dimension")
        tags = [None] * len(data) if labels is None else [_label(y) for y in labels]
        if len(tags) != len(data):
            raise ValueError(f"got {len(tags)} labels for {len(data)} samples")
        self._dataset = data
        self._labels = tags
        self._begin()

    def step(self) -> Optional[Event]:
        if self._state.status == ExecutionStatus.IDLE:
            raise RuntimeError("Engine not started; call start(dataset) first")

        if self._position < self.latest_step:
            self._goto(self._position + 1)
            self._state.status = self._derive_status(ExecutionStatus.RUNNING)
            return self._state.last_event

        if not self._has_pending_work():
            self._state.status = ExecutionStatus.COMPLETED
            return None

        alg = self._algorithm
        if alg.is_finished():
            next_index = self._state.input_index + 1
            label = self._labels[next_index]
            if label is None:
                alg.start_input(self._dataset[next_index])
            else:
                alg.start_input(self._dataset[next_index], label)
            self._state.input_index = next_index

        step_number = self._state.step_number + 1
        event = alg.step().with_step(step_number)

        self._state.step_number = step_number
        self._state.phase = alg.phase
        self._state.algorithm_state = alg.get_state()
        self._state.last_event = event
        self._position = step_number
        self._state.status = self._derive_status(ExecutionStatus.RUNNING)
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
        if self._state.status != ExecutionStatus.IDLE:
            self._begin()
        else:
            self._algorithm.reset()
            self._history.clear()
            self._state = ExecutionState()
            self._position = 0

    def step_back(self) -> Optional[Event]:
        """Move one step back. Returns the event that was undone (it stays recorded)."""
        if self._position == 0:
            return None
        undone = self._state.last_event
        self.seek(self._position - 1)
        return undone

    def seek(self, step: int) -> None:
        """Show the state after `step`, keeping the recorded future."""
        if self._state.status == ExecutionStatus.IDLE:
            raise RuntimeError("Engine not started; call start(dataset) first")
        if not 0 <= step <= self.latest_step:
            raise IndexError(f"step {step} is outside the recorded range 0..{self.latest_step}")
        self._goto(step)
        self._state.status = self._derive_status(ExecutionStatus.PAUSED)

    def discard_future(self) -> None:
        """Forget every recorded step after the current position."""
        self._history.restore(self._position)

    # ------------------------------------------------------------ dataset edits

    def add_sample(self, sample: Any, label: Optional[int] = None) -> int:
        """Append a sample (with an optional class label); it is processed after the existing ones.
        Returns its index."""
        x = as_vector(sample, "sample")
        if self._dataset and x.shape != self._dataset[0].shape:
            raise ValueError(f"sample dimension {x.size} does not match dataset dimension {self._dataset[0].size}")
        self._dataset.append(x)
        self._labels.append(_label(label))
        if self._state.status != ExecutionStatus.IDLE:
            self._state.status = self._derive_status(ExecutionStatus.PAUSED)
        return len(self._dataset) - 1

    def remove_sample(self, index: int) -> None:
        """Remove a sample and the recorded steps that processed it or anything after it.

        If the current position lies in the discarded part, the engine moves to the
        last step before the sample was presented.
        """
        if not 0 <= index < len(self._dataset):
            raise IndexError(f"sample index {index} out of range")
        if self._state.status != ExecutionStatus.IDLE:
            keep = self._last_step_before_input(index)
            self._history.restore(keep)
            if self._position > keep:
                self._goto(keep)
        del self._dataset[index]
        del self._labels[index]
        if self._state.status != ExecutionStatus.IDLE:
            self._state.status = self._derive_status(ExecutionStatus.PAUSED)

    def move_sample(self, index: int, to: int) -> None:
        """Move a sample to position `to` in the presentation order.

        Like remove_sample, the recorded steps that processed the earlier of the two
        positions or anything after it are discarded.
        """
        n = len(self._dataset)
        if not (0 <= index < n and 0 <= to < n):
            raise IndexError(f"sample index {index} or target {to} out of range")
        if index == to:
            return
        if self._state.status != ExecutionStatus.IDLE:
            keep = self._last_step_before_input(min(index, to))
            self._history.restore(keep)
            if self._position > keep:
                self._goto(keep)
        self._dataset.insert(to, self._dataset.pop(index))
        self._labels.insert(to, self._labels.pop(index))
        if self._state.status != ExecutionStatus.IDLE:
            self._state.status = self._derive_status(ExecutionStatus.PAUSED)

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
        self._position = 0
        self._state.status = self._derive_status(ExecutionStatus.READY)

    def _goto(self, step: int) -> None:
        snapshot = self._history.get(step)
        self._algorithm.restore_state(snapshot.algorithm_state)
        self._state = copy.deepcopy(snapshot.execution_state)
        self._position = step

    def _has_pending_work(self) -> bool:
        return not self._algorithm.is_finished() or self._state.input_index < len(self._dataset) - 1

    def _derive_status(self, active: ExecutionStatus) -> ExecutionStatus:
        if not self._has_pending_work():
            return ExecutionStatus.COMPLETED
        if self._position == 0:
            return ExecutionStatus.READY
        return ExecutionStatus.PAUSED if active == ExecutionStatus.READY else active

    def _last_step_before_input(self, index: int) -> int:
        """Last recorded step whose state does not involve input `index` yet."""
        keep = 0
        for step in range(len(self._history)):
            if self._history.get(step).execution_state.input_index >= index:
                break
            keep = step
        return keep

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


def _label(value: Any) -> Optional[int]:
    """None, or the label as an int (negative numbers and NaN mean unlabeled)."""
    if value is None:
        return None
    value = float(value)
    return None if np.isnan(value) or value < 0 else int(value)
