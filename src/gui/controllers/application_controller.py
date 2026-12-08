from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from art.algorithms.base import BaseART
from art.execution import Event, ExecutionEngine, ExecutionStatus
from gui.algorithms import ALGORITHMS, AlgorithmAdapter
from gui.models import CategoryView, Dataset, ExecutionView, InputRecord, Probe

_ERRORS = (ValueError, RuntimeError, TypeError, IndexError)
REGION_RESOLUTION = 160  # region map is REGION_RESOLUTION² samples of the visible area, at any zoom
UNIT_RECT = (0.0, 1.0, 0.0, 1.0)  # x0, x1, y0, y1
_FAST_TICK_BUDGET = 0.015  # seconds of stepping per timer tick at maximum speed


def carry_values(source: AlgorithmAdapter, values: Mapping[str, Any], target: AlgorithmAdapter) -> Dict[str, Any]:
    """Editor values for `target` that keep what `source` shares with it.

    A lower vigilance the source does not have starts at the same ratio to ρ as in
    the target's defaults (e.g. ρ_lb/ρ_ub = 0.8/0.9), so it stays below ρ. ARTMAP's
    baseline vigilance means something else than ρ, so it is not carried in or out.
    """
    defaults = target.default_values()
    result = {k: values[k] for k in defaults if k in values}
    if source.supervised != target.supervised:
        result.pop("rho", None)
        values = {k: v for k, v in values.items() if k != "rho"}
    if "rho_lb" in defaults and "rho_lb" not in values and "rho" in values and defaults.get("rho"):
        spec = next(p for p in target.parameters if p.key == "rho_lb")
        result["rho_lb"] = round(float(values["rho"]) * defaults["rho_lb"] / defaults["rho"], spec.decimals)
    return target.normalize_values({**defaults, **result})


class ApplicationController(QObject):
    """Connects the panels with the execution engine. Contains no ART mathematics.

    Algorithm-specific knowledge comes from the active `AlgorithmAdapter`.
    After every change it emits an immutable `ExecutionView`.
    """

    view_changed = pyqtSignal(object)
    notice = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, algorithms: Sequence[AlgorithmAdapter] = ALGORITHMS, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        if not algorithms:
            raise ValueError("at least one algorithm is required")
        self._adapters: Dict[str, AlgorithmAdapter] = {a.key: a for a in algorithms}
        self._adapter: AlgorithmAdapter = algorithms[0]
        self._values: Dict[str, Any] = self._adapter.default_values()
        self._unbounded = False
        self._parameters: Any = self._adapter.build_parameters(self._values, unbounded=False)
        self._dataset: Dataset = Dataset.empty()
        self._algorithm: BaseART = self._adapter.create()
        self._engine = ExecutionEngine(self._algorithm)
        self._events: List[Event] = []
        self._records: Dict[int, InputRecord] = {}
        self._selected_sample: Optional[int] = None
        self._add_label: Optional[int] = None  # class given to points added by clicking
        self._selected_category: Optional[int] = None
        self._show_regions = False
        self._region_view: Tuple[float, float, float, float] = UNIT_RECT
        self._region_cache: Tuple[Any, Any] = (None, (None, None))
        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._on_tick)
        self._rebuild(target_inputs=0)

    # ------------------------------------------------------------ configuration

    @property
    def algorithms(self) -> List[AlgorithmAdapter]:
        return list(self._adapters.values())

    def set_algorithm(self, key: str) -> None:
        adapter = self._adapters.get(key)
        if adapter is None:
            self._fail(f"Unknown algorithm '{key}'")
            return
        if adapter is self._adapter:
            return
        self._adapter = adapter
        self._values = adapter.default_values()
        self._parameters = adapter.build_parameters(self._values, unbounded=self._unbounded)
        self._selected_category = None
        self._rebuild(target_inputs=self._engine.inputs_completed)
        if adapter.supervised and self._dataset.n_samples and not self._dataset.has_labels:
            self.notice.emit(f"{adapter.name} learns from classes, but these points have none: they are only "
                             "classified. Generate a dataset or add points with a class.")
        else:
            self.notice.emit(f"Switched to {adapter.name}")
        self._emit_view()

    def set_mode(self, mode: str) -> None:
        """Switch to the same algorithm family in another mode (art, dual_vigilance, artmap),
        keeping shared parameter values."""
        target = next((a for a in self._adapters.values()
                       if a.family_key == self._adapter.family_key and a.mode == mode), None)
        if target is None or target is self._adapter:
            return
        values = carry_values(self._adapter, self._values, target)
        self.set_algorithm(target.key)
        self.set_parameters(values)

    def set_parameters(self, values: Mapping[str, Any]) -> bool:
        merged = self._adapter.normalize_values({**self._values, **values})
        try:
            parameters = self._adapter.build_parameters(merged, unbounded=self._unbounded)
        except _ERRORS as exc:
            self._fail(str(exc))
            self._emit_view()
            return False
        if merged == self._values:
            return True
        self._values = merged
        self._parameters = parameters
        progress = self._engine.inputs_completed
        self._rebuild(target_inputs=progress)
        if progress:
            self.notice.emit(f"Parameters changed: re-learned the first {progress} points with the new settings")
        self._emit_view()
        return True

    def set_unbounded(self, unbounded: bool) -> None:
        """Switch between the unit box (data in [0, 1]) and raw, unbounded coordinates.

        Going back to the unit box min-max normalizes data that lies outside it.
        """
        unbounded = bool(unbounded)
        if unbounded == self._unbounded:
            return
        self._timer.stop()
        self._unbounded = unbounded
        self._parameters = self._adapter.build_parameters(self._values, unbounded=unbounded)
        progress = self._engine.inputs_completed
        if not unbounded and not self._dataset.is_unit_range():
            self._dataset = self._dataset.normalized()
            progress = 0
            self.notice.emit("Unit box: the data was scaled into [0, 1] (min-max normalization)")
        else:
            self.notice.emit("Unbounded coordinates" if unbounded else "Unit box [0, 1]")
        self._rebuild(target_inputs=progress)
        self._emit_view()

    def set_region_view(self, x0: float, x1: float, y0: float, y1: float) -> None:
        """Visible plot area; the region map is computed over it at a fixed resolution."""
        self._region_view = (float(x0), float(x1), float(y0), float(y1))
        if self._show_regions:
            self._emit_view()

    def set_delay(self, milliseconds: int) -> None:
        self._timer.setInterval(max(0, int(milliseconds)))

    # ------------------------------------------------------------------ dataset

    def set_dataset(self, dataset: Dataset) -> bool:
        if not self._unbounded and not dataset.is_unit_range():
            self._fail("Dataset values must lie in [0, 1]. Normalize the dataset first or switch to unbounded.")
            return False
        self._timer.stop()
        self._dataset = dataset
        self._selected_sample = None
        self._selected_category = None
        self._rebuild(target_inputs=0)
        self.notice.emit(f"Dataset '{dataset.name}' loaded ({dataset.n_samples} points)")
        self._emit_view()
        return True

    def clear_dataset(self) -> None:
        self.set_dataset(Dataset.empty(self._dataset.n_dims if self._dataset.n_dims <= 2 else 2))
        self.notice.emit("Canvas cleared. Click on the plot to add points.")

    def set_add_label(self, label: Optional[int]) -> None:
        """Class of the points added by clicking (None = unlabeled test points)."""
        self._add_label = None if label is None or label < 0 else int(label)
        self._emit_view()

    def add_point(self, coordinates: Sequence[float], label: Any = "current") -> None:
        """Append a point; `label` defaults to the class chosen with set_add_label()."""
        point = np.asarray(coordinates, dtype=float)
        if not self._unbounded:
            point = np.clip(point, 0.0, 1.0)
        label = self._add_label if label == "current" else label
        try:
            dataset = self._dataset.with_point(point, label)
            index = self._engine.add_sample(point, label)
        except _ERRORS as exc:
            self._fail(str(exc))
            return
        self._dataset = dataset
        self._selected_sample = index
        self._emit_view()

    def remove_point(self, index: int) -> None:
        if not 0 <= index < self._dataset.n_samples:
            return
        progress = self._engine.inputs_completed
        was_processed = index < progress
        try:
            self._engine.remove_sample(index)
        except _ERRORS as exc:
            self._fail(str(exc))
            return
        self._dataset = self._dataset.without_point(index)
        self._resync()
        if was_processed:
            self._advance_until(lambda: self._engine.inputs_completed >= progress - 1)
            self.notice.emit(f"Point #{index + 1} removed; the network re-learned without it")
        if self._selected_sample is not None:
            if self._selected_sample == index:
                self._selected_sample = None
            elif self._selected_sample > index:
                self._selected_sample -= 1
        self._emit_view()

    # ---------------------------------------------------------------- selection

    def select_sample(self, index: Optional[int]) -> None:
        if index is not None and not 0 <= index < self._dataset.n_samples:
            index = None
        self._selected_sample = index
        if index is not None:  # one thing is inspected at a time
            self._selected_category = None
        self._emit_view()

    def select_category(self, category_id: Optional[int]) -> None:
        self._selected_category = category_id
        if category_id is not None:
            self._selected_sample = None
        self._emit_view()

    def set_show_regions(self, enabled: bool) -> None:
        self._show_regions = bool(enabled)
        self._emit_view()

    # ---------------------------------------------------------------- execution

    def toggle_play(self) -> None:
        if self._timer.isActive():
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self._dataset.n_samples == 0:
            self.notice.emit("Add some points first")
            return
        if self._engine.state.status == ExecutionStatus.COMPLETED:
            self.notice.emit("All points are processed. Add points or reset to run again.")
            return
        self._timer.start()
        self._emit_view()

    def pause(self) -> None:
        self._timer.stop()
        self._emit_view()

    def step(self) -> None:
        self._timer.stop()
        self._do_step()
        self._emit_view()

    def step_back(self) -> None:
        self._timer.stop()
        if self._engine.step_back() is None:
            self.notice.emit("Already at the beginning")
        self._emit_view()

    def run_to_end(self) -> None:
        self._timer.stop()
        self._advance_until(lambda: False)
        self._emit_view()

    def reset(self) -> None:
        self._timer.stop()
        if self._engine.position:
            self._engine.seek(0)
        self._emit_view()

    def seek(self, step: int) -> None:
        self._timer.stop()
        step = max(0, min(int(step), self._engine.latest_step))
        if step != self._engine.position:
            self._engine.seek(step)
        self._emit_view()

    def replay_sample(self, index: int) -> None:
        """Go to the moment just before the sample is presented."""
        record = self._records.get(index)
        if record is None:
            self.notice.emit("This point has not been presented yet")
            return
        self.seek(record.start_step - 1)

    def show_decision(self, index: int) -> None:
        """Go to the step that decided the sample's category, running the simulation if needed."""
        self._timer.stop()
        record = self._records.get(index)
        if record is None or record.end_step is None:
            if not self._advance_until(lambda: self._is_decided(index)):
                self.notice.emit("The simulation ended before this point was decided")
            record = self._records.get(index)
        if record is not None and record.end_step is not None and record.end_step != self._engine.position:
            self._engine.seek(record.end_step)
        self._selected_sample = index
        self._emit_view()

    def decide_now(self, index: int) -> None:
        """Present a waiting sample next (ahead of the others) and go to the step that decides it."""
        if self._is_decided(index) or index in self._records:
            self.show_decision(index)
            return
        if not 0 <= index < self._dataset.n_samples:
            return
        self._timer.stop()
        self._advance_until(lambda: self._algorithm.is_finished())  # finish the point being processed
        target = self._engine.inputs_completed
        if index != target:
            try:
                self._engine.move_sample(index, target)
            except _ERRORS as exc:
                self._fail(str(exc))
                return
            self._dataset = self._dataset.with_moved(index, target)
            self._resync()
            self.notice.emit(f"Point #{index + 1} is presented now; it becomes point #{target + 1}")
        self.show_decision(target)

    def probe(self, category_id: int, point: Sequence[float]) -> Optional[Probe]:
        """Choice and match of a category for a location (no learning), or None if unavailable."""
        x = np.asarray(point, dtype=float)
        if x.size != self._dataset.n_dims or not 0 <= category_id < len(self._algorithm.categories):
            return None
        if not self._unbounded:
            x = np.clip(x, 0.0, 1.0)
        try:
            choices, matches = self._algorithm.evaluate(x[None, :])
        except (NotImplementedError, *_ERRORS):
            return None
        choices, matches = choices[0], matches[0]
        return Probe(
            category_id=category_id,
            point=tuple(float(v) for v in x),
            choice=float(choices[category_id]),
            match=float(matches[category_id]),
            rank=1 + int(np.sum(choices > choices[category_id])),
            n_categories=len(choices),
            vigilance=float(self._parameters.rho),
            lower_vigilance=getattr(self._parameters, "rho_lb", None),
            label=self._algorithm.categories[category_id].label,
        )

    def show_category_creation(self, category_id: int) -> None:
        """Go to the step that created the category."""
        step = next((e.step for e in self._events
                     if e.type_name == "CATEGORY_CREATED" and e.category_id == category_id), None)
        if step is None:
            self.notice.emit(f"C{category_id} has not been created in the recorded history")
            return
        self.seek(step)

    def view(self) -> ExecutionView:
        return self._build_view()

    # ---------------------------------------------------------------- internals

    def _fail(self, message: str) -> None:
        self.error_occurred.emit(message)

    def _is_decided(self, index: int) -> bool:
        record = self._records.get(index)
        return record is not None and record.end_step is not None

    def _rebuild(self, target_inputs: int) -> None:
        """Fresh algorithm + engine on the current dataset, run until `target_inputs` are processed."""
        algorithm = self._adapter.create()
        algorithm.initialize(self._parameters)
        engine = ExecutionEngine(algorithm)
        engine.start(self._dataset.data, labels=[None if y < 0 else int(y) for y in self._dataset.labels])
        self._algorithm, self._engine = algorithm, engine
        self._resync()
        if target_inputs > 0:
            self._advance_until(lambda: engine.inputs_completed >= target_inputs)

    def _advance_until(self, done) -> bool:
        """Step until `done()` is true or nothing is left. Returns done()."""
        try:
            while not done():
                if self._engine.step() is None:
                    break
                self._sync_new()
        except _ERRORS as exc:
            self._timer.stop()
            self._fail(str(exc))
        self._sync_new()
        return bool(done())

    def _do_step(self) -> bool:
        try:
            event = self._engine.step()
        except _ERRORS as exc:
            self._timer.stop()
            self._fail(str(exc))
            return False
        self._sync_new()
        return event is not None

    def _on_tick(self) -> None:
        if self._timer.interval() == 0:
            deadline = time.perf_counter() + _FAST_TICK_BUDGET
            while time.perf_counter() < deadline and self._do_step():
                pass
        else:
            self._do_step()
        if self._engine.state.status == ExecutionStatus.COMPLETED:
            self._timer.stop()
        self._emit_view()

    def _resync(self) -> None:
        """Rebuild the event cache and input records from the engine history."""
        self._events = []
        self._records = {}
        self._sync_new()

    def _sync_new(self) -> None:
        history = self._engine.history
        for step in range(len(self._events) + 1, len(history)):
            event = history.get(step).event
            self._events.append(event)
            record = self._records.get(event.input_index)
            if record is None:
                record = self._records[event.input_index] = InputRecord(start_step=event.step)
            category = self._adapter.assignment(event)
            if category is not None:
                record.end_step = event.step
                record.category = category

    def _emit_view(self) -> None:
        self.view_changed.emit(self._build_view())

    def _status(self) -> str:
        if self._dataset.n_samples == 0:
            return "empty"
        if self._timer.isActive():
            return "running"
        status = self._engine.state.status
        if status == ExecutionStatus.COMPLETED:
            return "completed"
        if self._engine.position == 0:
            return "ready"
        return "paused"

    def _events_of_input(self, index: int, until: int) -> Tuple[Event, ...]:
        record = self._records.get(index)
        if record is None or record.start_step > until:
            return ()
        end = until if record.end_step is None else min(until, record.end_step)
        return tuple(self._events[record.start_step - 1 : end])

    def _region_rect(self) -> Optional[Tuple[float, float, float, float]]:
        x0, x1, y0, y1 = self._region_view
        if not self._unbounded:  # bounded algorithms cannot classify outside the unit box
            x0, x1, y0, y1 = max(x0, 0.0), min(x1, 1.0), max(y0, 0.0), min(y1, 1.0)
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, x1, y0, y1

    def _regions(self, categories: Tuple[CategoryView, ...]):
        """(labels, learns, rect): category id per grid cell over `rect`, whether that category would
        learn there (False: the point only passes the lower vigilance), or (None, None, None)."""
        rect = self._region_rect()
        if not self._show_regions or self._dataset.n_dims != 2 or not categories or rect is None:
            return None, None, None
        key = (self._adapter.key, repr(self._parameters), rect, b"".join(c.weight.tobytes() for c in categories))
        if self._region_cache[0] == key:
            return self._region_cache[1]
        x0, x1, y0, y1 = rect
        cells = (np.arange(REGION_RESOLUTION) + 0.5) / REGION_RESOLUTION
        gx, gy = np.meshgrid(x0 + cells * (x1 - x0), y0 + cells * (y1 - y0), indexing="ij")
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        shape = (REGION_RESOLUTION, REGION_RESOLUTION)
        try:
            winners, match = self._algorithm.classify(grid)
        except NotImplementedError:
            result = (None, None, None)
        else:
            with np.errstate(invalid="ignore"):
                learns = match >= self._parameters.rho
            result = (winners.reshape(shape), learns.reshape(shape), rect)
        self._region_cache = (key, result)
        return result

    def _build_view(self) -> ExecutionView:
        eng, adapter, ds = self._engine, self._adapter, self._dataset
        position = eng.position
        n_dims = ds.n_dims

        assignments: Dict[int, int] = {}
        for index, record in self._records.items():
            if record.end_step is not None and record.end_step <= position:
                assignments[index] = record.category
        counts: Dict[int, int] = {}
        for cid in assignments.values():
            counts[cid] = counts.get(cid, 0) + 1

        def category_view(c) -> CategoryView:
            weight = np.asarray(c.weight, dtype=float)
            return CategoryView(
                id=int(c.id),
                weight=weight,
                n_points=counts.get(int(c.id), 0),
                shape=adapter.category_shape(weight, n_dims, self._parameters),
                cluster=getattr(c, "cluster", None),
                reach=adapter.reach_shape(weight, n_dims, self._parameters),
                label=getattr(c, "label", None),
            )

        categories = tuple(category_view(c) for c in self._algorithm.categories)

        last = self._events[position - 1] if position > 0 else None
        current = last.input_index if last is not None else None
        current_events = self._events_of_input(current, position) if current is not None else ()
        input_vector = None
        if current is not None and current < ds.n_samples:
            input_vector = adapter.input_vector(ds.data[current], self._parameters)

        selected = self._selected_sample
        selected_record = self._records.get(selected) if selected is not None else None
        selected_events = self._events_of_input(selected, position) if selected is not None else ()

        status = self._status()
        running = status == "running"
        has_work = status in ("ready", "paused", "running")
        selected_category = self._selected_category
        if selected_category is not None and all(c.id != selected_category for c in categories):
            selected_category = None

        regions, region_learns, region_rect = self._regions(categories)
        return ExecutionView(
            algorithm=adapter,
            dataset=ds,
            parameter_values=dict(self._values),
            status=status,
            position=position,
            latest_step=eng.latest_step,
            n_inputs=ds.n_samples,
            processed=eng.inputs_completed,
            current_input=current,
            last_event=last,
            events=tuple(self._events),
            current_events=current_events,
            categories=categories,
            assignments=assignments,
            category_states=adapter.category_states(current_events),
            category_notes=adapter.category_notes(current_events),
            input_vector=input_vector,
            input_labels=tuple(adapter.input_labels(n_dims, self._parameters)),
            regions=regions,
            region_learns=region_learns,
            region_rect=region_rect,
            unbounded=self._unbounded,
            show_regions=self._show_regions,
            selected_sample=selected,
            selected_record=selected_record,
            selected_events=selected_events,
            selected_category=selected_category,
            cluster_of={c.id: c.cluster for c in categories if c.cluster is not None},
            class_of={c.id: c.label for c in categories if c.label is not None} if adapter.supervised else {},
            supervised=adapter.supervised,
            add_label=self._add_label,
            running=running,
            can_play=has_work,
            can_step=has_work,
            can_back=position > 0,
            can_reset=position > 0,
            can_add_points=n_dims == 2,
        )
