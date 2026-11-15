import numpy as np
import pytest

from art.algorithms.base import BaseART
from art.algorithms.fuzzy_art import FuzzyART, FuzzyARTEventType as T, FuzzyARTParameters
from art.execution import Event, ExecutionEngine, ExecutionStatus

DATASET = [[0.2, 0.8], [0.2, 0.8], [0.0, 0.0]]
# Event counts per input: new category -> 2, resonance -> 5, reject + create -> 5
EXPECTED_TOTAL_EVENTS = 2 + 5 + 5


@pytest.fixture
def engine():
    return ExecutionEngine(FuzzyART(FuzzyARTParameters(alpha=0.001, beta=1.0, rho=0.75)))


class StubART(BaseART):
    """Trivial algorithm: one transition per input. Proves engine is algorithm-agnostic."""

    def initialize(self, parameters):
        self.reset()

    def start_input(self, input_vector):
        self._s["idx"] += 1
        self._s["active"] = True

    def step(self):
        self._s["active"] = False
        self._s["count"] += 1
        return Event(type="TICK", input_index=self._s["idx"])

    def get_state(self):
        return dict(self._s)

    def restore_state(self, state):
        self._s = dict(state)

    def is_finished(self):
        return not self._s["active"]

    def reset(self):
        self._s = {"idx": -1, "active": False, "count": 0}

    @property
    def phase(self):
        return "ACTIVE" if self._s["active"] else "IDLE"

    def __init__(self):
        self.reset()


class TestControlFlow:
    def test_step_before_start_raises(self, engine):
        with pytest.raises(RuntimeError):
            engine.step()

    def test_start_with_empty_dataset_raises(self, engine):
        with pytest.raises(ValueError):
            engine.start([])

    def test_start_sets_ready_and_initial_snapshot(self, engine):
        engine.start(DATASET)
        assert engine.state.status == ExecutionStatus.READY
        assert engine.state.step_number == 0
        assert len(engine.history) == 1

    def test_single_step_records_history(self, engine):
        engine.start(DATASET)
        event = engine.step()
        assert event.type == T.CHOICE_CALCULATED
        assert event.step == 1
        assert engine.state.last_event is event
        assert engine.state.status == ExecutionStatus.RUNNING
        assert engine.state.input_index == 0
        assert len(engine.history) == 2

    def test_run_to_completion(self, engine):
        engine.start(DATASET)
        events = engine.run_to_completion()
        assert len(events) == EXPECTED_TOTAL_EVENTS
        assert [e.step for e in events] == list(range(1, EXPECTED_TOTAL_EVENTS + 1))
        assert engine.state.status == ExecutionStatus.COMPLETED
        assert engine.step() is None
        assert len(engine.algorithm.categories) == 2
        assert [e.input_index for e in events][-1] == 2

    def test_run_until_input_complete_stops_at_input_boundary(self, engine):
        engine.start(DATASET)
        first = engine.run_until_input_complete()
        assert [e.type for e in first] == [T.CHOICE_CALCULATED, T.CATEGORY_CREATED]
        assert engine.state.status == ExecutionStatus.RUNNING
        second = engine.run_until_input_complete()
        assert len(second) == 5
        assert {e.input_index for e in second} == {1}

    def test_on_event_callback_receives_all_events(self, engine):
        engine.start(DATASET)
        seen = []
        events = engine.run_to_completion(on_event=seen.append)
        assert seen == events

    def test_pause_stops_run(self, engine):
        engine.start(DATASET)
        events = engine.run_to_completion(on_event=lambda e: engine.pause())
        assert len(events) == 1
        assert engine.state.status == ExecutionStatus.PAUSED
        # can resume
        rest = engine.run_to_completion()
        assert len(events) + len(rest) == EXPECTED_TOTAL_EVENTS
        assert engine.state.status == ExecutionStatus.COMPLETED

    def test_reset_restarts_execution(self, engine):
        engine.start(DATASET)
        engine.run_to_completion()
        engine.reset()
        assert engine.state.status == ExecutionStatus.READY
        assert engine.state.step_number == 0
        assert len(engine.history) == 1
        assert engine.algorithm.categories == []
        assert len(engine.run_to_completion()) == EXPECTED_TOTAL_EVENTS

    def test_reset_before_start(self, engine):
        engine.reset()
        assert engine.state.status == ExecutionStatus.IDLE


class TestStepBack:
    def test_step_back_at_start_returns_none(self, engine):
        engine.start(DATASET)
        assert engine.step_back() is None

    def test_step_back_reverts_last_event(self, engine):
        engine.start(DATASET)
        e1 = engine.step()
        e2 = engine.step()
        reverted = engine.step_back()
        assert reverted is e2 or reverted == e2
        assert engine.state.step_number == 1
        assert engine.state.last_event == e1
        assert engine.state.status == ExecutionStatus.PAUSED
        assert len(engine.history) == 2

    def test_step_back_to_initial_state(self, engine):
        engine.start(DATASET)
        engine.step()
        engine.step()
        engine.step_back()
        engine.step_back()
        assert engine.state.step_number == 0
        assert engine.state.status == ExecutionStatus.READY
        assert engine.algorithm.categories == []

    def test_step_back_restores_algorithm_weights(self, engine):
        engine.start([[0.2, 0.8], [0.4, 0.6]])
        engine.run_until_input_complete()
        before = engine.algorithm.categories[0].weight.copy()
        while engine.state.status != ExecutionStatus.COMPLETED:
            engine.step()
        assert not np.allclose(engine.algorithm.categories[0].weight, before)
        # undo the five transitions of the second input
        for _ in range(5):
            engine.step_back()
        np.testing.assert_allclose(engine.algorithm.categories[0].weight, before)
        assert engine.state.input_index == 0

    def test_replay_after_step_back_is_deterministic(self, engine):
        engine.start(DATASET)
        original = engine.run_to_completion()
        for _ in range(4):
            engine.step_back()
        replay = engine.run_to_completion()
        assert [e.to_dict() for e in replay] == [e.to_dict() for e in original[-4:]]
        assert engine.state.status == ExecutionStatus.COMPLETED


class TestHistory:
    def test_events_sequence_matches_run(self, engine):
        engine.start(DATASET)
        produced = engine.run_to_completion()
        assert engine.events == produced

    def test_snapshots_are_independent_of_later_changes(self, engine):
        engine.start([[0.2, 0.8], [0.4, 0.6]])
        engine.run_until_input_complete()
        snap = engine.history.latest
        weight_then = snap.algorithm_state.categories[0].weight.copy()
        engine.run_to_completion()
        np.testing.assert_allclose(snap.algorithm_state.categories[0].weight, weight_then)

    def test_history_restore_truncates(self, engine):
        engine.start(DATASET)
        engine.run_to_completion()
        snap = engine.history.restore(2)
        assert snap.step_number == 2
        assert len(engine.history) == 3

    def test_history_restore_out_of_range(self, engine):
        engine.start(DATASET)
        with pytest.raises(IndexError):
            engine.history.restore(10)


class TestAlgorithmAgnostic:
    def test_engine_runs_arbitrary_algorithm(self):
        engine = ExecutionEngine(StubART())
        engine.start([[0.1], [0.2], [0.3]])
        events = engine.run_to_completion()
        assert [e.type_name for e in events] == ["TICK"] * 3
        assert [e.input_index for e in events] == [0, 1, 2]
        assert engine.state.status == ExecutionStatus.COMPLETED

    def test_step_back_with_arbitrary_algorithm(self):
        alg = StubART()
        engine = ExecutionEngine(alg)
        engine.start([[0.1], [0.2], [0.3]])
        engine.run_to_completion()
        engine.step_back()
        assert alg.get_state()["count"] == 2
        assert engine.state.input_index == 1
