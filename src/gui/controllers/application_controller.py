from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from art.algorithms.base import BaseART
from art.algorithms.fuzzy_art import FuzzyART
from art.execution import Event, ExecutionEngine, ExecutionStatus
from gui.models import CategoryView, Dataset, ExecutionView

_SELECTED_EVENTS = {"CATEGORY_SELECTED", "VIGILANCE_TESTED"}
_REJECTED_EVENT = "CATEGORY_REJECTED"
_RESONANT_EVENTS = {"RESONANCE", "WEIGHTS_UPDATED", "CATEGORY_CREATED"}
_ASSIGNING_EVENTS = {"WEIGHTS_UPDATED", "CATEGORY_CREATED"}
_ERRORS = (ValueError, RuntimeError, TypeError)


class ApplicationController(QObject):
    """Connects GUI panels with the Execution Engine. Contains no ART mathematics."""

    view_changed = pyqtSignal(object)
    events_logged = pyqtSignal(object)
    event_reverted = pyqtSignal(object)
    log_cleared = pyqtSignal()
    notice = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, algorithm_factory: Optional[Callable[[], BaseART]] = None, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._algorithm: BaseART = (algorithm_factory or FuzzyART)()
        self._engine = ExecutionEngine(self._algorithm)
        self._parameters = None
        self._dataset: Optional[Dataset] = None
        self._log: List[Event] = []
        self._assignments: Dict[int, int] = {}
        self._selected_sample: Optional[int] = None
        self._selected_category: Optional[int] = None
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._on_tick)

    def set_delay(self, milliseconds: int) -> None:
        self._timer.setInterval(max(0, int(milliseconds)))

    def apply_parameters(self, parameters, silent: bool = False) -> bool:
        if not self._config_editable():
            self._fail("Parameters cannot be changed while execution is in progress. Reset first.")
            return False
        try:
            self._algorithm.initialize(parameters)
        except _ERRORS as exc:
            self._fail(str(exc))
            return False
        self._parameters = parameters
        self._discard_execution()
        if not silent:
            self.notice.emit("Parameters applied")
        self._emit_view()
        return True

    def set_dataset(self, dataset: Dataset) -> bool:
        if not self._config_editable():
            self._fail("The dataset cannot be changed while execution is in progress. Reset first.")
            return False
        if not dataset.is_unit_range():
            self._fail("Dataset values must lie in [0, 1]. Normalize the dataset first.")
            return False
        self._dataset = dataset
        self._selected_sample = None
        self._discard_execution()
        self.notice.emit(f"Dataset '{dataset.name}' loaded ({dataset.n_samples} samples)")
        self._emit_view()
        return True

    def select_sample(self, index: int) -> None:
        self._selected_sample = index
        self._emit_view()

    def select_category(self, category_id: int) -> None:
        self._selected_category = category_id
        self._emit_view()

    def start(self) -> None:
        if not self._ensure_started():
            return
        if self._engine.state.status == ExecutionStatus.COMPLETED:
            self.notice.emit("Execution already completed")
            return
        self._timer.start()
        self._emit_view()

    def step(self) -> None:
        if self._timer.isActive() or not self._ensure_started():
            return
        self._do_step()
        self._emit_view()

    def pause(self) -> None:
        self._timer.stop()
        if self._engine.state.status != ExecutionStatus.IDLE:
            self._engine.pause()
        self._emit_view()

    def run_to_completion(self) -> None:
        if not self._ensure_started():
            return
        self._timer.stop()
        try:
            events = self._engine.run_to_completion()
        except _ERRORS as exc:
            self._fail(str(exc))
            self._emit_view()
            return
        self._record(events)
        self._emit_view()

    def step_back(self) -> None:
        if self._timer.isActive():
            return
        try:
            reverted = self._engine.step_back()
        except _ERRORS as exc:
            self._fail(str(exc))
            return
        if reverted is None:
            self.notice.emit("Already at the initial state")
            return
        if self._log:
            self._log.pop()
        if reverted.type_name in _ASSIGNING_EVENTS:
            self._assignments.pop(reverted.input_index, None)
        self.event_reverted.emit(reverted)
        self._emit_view()

    def reset(self) -> None:
        self._timer.stop()
        if self._engine.state.status != ExecutionStatus.IDLE:
            try:
                self._engine.reset()
            except _ERRORS as exc:
                self._fail(str(exc))
        self._log.clear()
        self._assignments.clear()
        self._selected_category = None
        self.log_cleared.emit()
        self._emit_view()

    def view(self) -> ExecutionView:
        return self._build_view()

    def _fail(self, message: str) -> None:
        self.error_occurred.emit(message)

    def _config_editable(self) -> bool:
        st = self._engine.state
        return not self._timer.isActive() and (st.status == ExecutionStatus.IDLE or st.step_number == 0)

    def _discard_execution(self) -> None:
        self._timer.stop()
        self._algorithm.reset()
        self._engine = ExecutionEngine(self._algorithm)
        self._log.clear()
        self._assignments.clear()
        self._selected_category = None
        self.log_cleared.emit()

    def _ensure_started(self) -> bool:
        if self._engine.state.status != ExecutionStatus.IDLE:
            return True
        if self._dataset is None:
            self._fail("Load or generate a dataset first.")
            return False
        if self._parameters is None:
            self._fail("Apply the algorithm parameters first.")
            return False
        try:
            self._engine.start(self._dataset.data)
        except _ERRORS as exc:
            self._fail(str(exc))
            return False
        self._log.clear()
        self._assignments.clear()
        self.log_cleared.emit()
        return True

    def _do_step(self) -> bool:
        try:
            event = self._engine.step()
        except _ERRORS as exc:
            self._timer.stop()
            self._fail(str(exc))
            return False
        if event is None:
            return False
        self._record([event])
        return True

    def _on_tick(self) -> None:
        advanced = self._do_step()
        if not advanced or self._engine.state.status == ExecutionStatus.COMPLETED:
            self._timer.stop()
        self._emit_view()

    def _record(self, events: List[Event]) -> None:
        if not events:
            return
        for e in events:
            self._log.append(e)
            if e.type_name in _ASSIGNING_EVENTS and e.category_id is not None:
                self._assignments[e.input_index] = e.category_id
        self.events_logged.emit(list(events))

    def _emit_view(self) -> None:
        self.view_changed.emit(self._build_view())

    def _status_text(self) -> str:
        if self._timer.isActive():
            return "Running"
        return {
            ExecutionStatus.IDLE: "Ready", ExecutionStatus.READY: "Ready",
            ExecutionStatus.RUNNING: "Stepping", ExecutionStatus.PAUSED: "Paused",
            ExecutionStatus.COMPLETED: "Completed",
        }[self._engine.state.status]

    def _scan_current_input(self):
        rejected: List[int] = []
        match = vigilance = passed = None
        if self._log:
            current = self._log[-1].input_index
            for e in reversed(self._log):
                if e.input_index != current:
                    break
                if e.type_name == _REJECTED_EVENT and e.category_id is not None and e.category_id not in rejected:
                    rejected.append(e.category_id)
                if match is None and "match_value" in e.data:
                    match = float(e.data["match_value"])
                    vig = e.data.get("vigilance")
                    vigilance = float(vig) if vig is not None else None
                if passed is None and "passed" in e.data:
                    passed = bool(e.data["passed"])
        return rejected, match, vigilance, passed

    def _build_view(self) -> ExecutionView:
        st = self._engine.state
        alg = self._algorithm
        ds = self._dataset
        categories = tuple(CategoryView(int(c.id), np.asarray(c.weight, dtype=float)) for c in getattr(alg, "categories", ()))
        params = getattr(alg, "parameters", None)
        complement = bool(getattr(params, "complement_coding", False))
        dims = ds.n_dims if ds else 0
        input_size = len(categories[0].weight) if categories else (dims * 2 if complement else dims)
        last = self._log[-1] if self._log else None
        rejected, match, vigilance, passed = self._scan_current_input()
        states: Dict[int, str] = {cid: "rejected" for cid in rejected}
        if last is not None and last.category_id is not None:
            if last.type_name in _RESONANT_EVENTS:
                states[last.category_id] = "resonant"
            elif last.type_name in _SELECTED_EVENTS:
                states[last.category_id] = "active"

        started = st.status != ExecutionStatus.IDLE
        completed = st.status == ExecutionStatus.COMPLETED
        auto = self._timer.isActive()
        can_go = ds is not None and not auto and not completed

        return ExecutionView(
            dataset=ds, status=self._status_text(), phase=st.phase,
            n_inputs=ds.n_samples if ds else 0,
            current_input=last.input_index if last is not None else None,
            step_number=st.step_number, categories=categories,
            assignments=dict(self._assignments), category_states=states,
            input_size=input_size, complement_coded=complement,
            last_event=last, last_match=match, last_vigilance=vigilance,
            last_passed=passed, selected_sample=self._selected_sample,
            selected_category=self._selected_category, running=auto,
            can_start=can_go, can_step=can_go,
            can_back=not auto and st.step_number > 0, can_pause=auto,
            can_run=can_go, can_reset=started,
            config_editable=self._config_editable(),
        )
