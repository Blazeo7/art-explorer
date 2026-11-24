import numpy as np
import pytest

from art.algorithms.dual_vigilance_fuzzy_art import (
    DualVigilanceFuzzyART,
    DualVigilanceFuzzyARTParameters,
    DualVigilancePhase,
)
from art.algorithms.fuzzy_art import FuzzyART, FuzzyARTEventType as T, FuzzyARTParameters
from art.execution import ExecutionEngine, ExecutionStatus


def run_input(alg, x):
    alg.start_input(x)
    events = []
    while not alg.is_finished():
        events.append(alg.step())
    return events


def types(events):
    return [e.type for e in events]


@pytest.fixture
def alg():
    # For a single-point category at 0.2 the match of x is 1 - |x - 0.2| (1-D, complement coded):
    # distance ≤ 0.1 → resonance, 0.1–0.3 → same cluster, > 0.3 → new cluster
    return DualVigilanceFuzzyART(DualVigilanceFuzzyARTParameters(rho=0.9, rho_lb=0.7))


class TestParameters:
    def test_lower_vigilance_must_not_exceed_upper(self):
        with pytest.raises(ValueError):
            DualVigilanceFuzzyARTParameters(rho=0.6, rho_lb=0.7)

    def test_inherits_fuzzy_validation(self):
        with pytest.raises(ValueError):
            DualVigilanceFuzzyARTParameters(beta=0.0)

    def test_rejects_plain_fuzzy_parameters(self):
        with pytest.raises(TypeError):
            DualVigilanceFuzzyART(FuzzyARTParameters())

    def test_initialize_from_mapping(self):
        a = DualVigilanceFuzzyART({"rho": 0.9, "rho_lb": 0.5})
        assert a.parameters.rho_lb == 0.5


class TestTransitions:
    def test_first_input_starts_cluster_zero(self, alg):
        events = run_input(alg, [0.2])
        assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_CREATED]
        assert events[-1].data["cluster"] == 0
        assert alg.categories[0].cluster == 0

    def test_passing_upper_vigilance_learns_like_fuzzy_art(self, alg):
        run_input(alg, [0.2])
        events = run_input(alg, [0.25])
        assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED, T.RESONANCE,
                                 T.WEIGHTS_UPDATED]
        assert events[2].data["passed"] is True and events[2].data["passed_lower"] is True
        assert len(alg.categories) == 1

    def test_passing_only_lower_vigilance_extends_cluster(self, alg):
        run_input(alg, [0.2])
        events = run_input(alg, [0.4])
        assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED, T.CATEGORY_CREATED]
        vigilance, created = events[2], events[3]
        assert vigilance.data["passed"] is False and vigilance.data["passed_lower"] is True
        assert created.category_id == 1
        assert created.data["cluster"] == 0 and created.data["parent"] == 0
        assert [c.cluster for c in alg.categories] == [0, 0]
        assert alg.clusters == {0: [0, 1]}

    def test_failing_both_vigilances_creates_new_cluster(self, alg):
        run_input(alg, [0.2])
        events = run_input(alg, [0.95])
        assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED,
                                 T.CATEGORY_REJECTED, T.CATEGORY_CREATED]
        assert events[3].data["vigilance"] == 0.7, "reset is decided by the lower vigilance"
        assert events[-1].data["cluster"] == 1
        assert "parent" not in events[-1].data

    def test_extension_phase_is_exposed(self, alg):
        run_input(alg, [0.2])
        alg.start_input([0.4])
        for _ in range(3):
            alg.step()
        assert alg.phase == DualVigilancePhase.EXTENSION.value
        assert not alg.is_finished()

    def test_equal_vigilances_behave_like_fuzzy_art(self):
        data = np.random.default_rng(4).uniform(size=(40, 2))
        dual = DualVigilanceFuzzyART(DualVigilanceFuzzyARTParameters(rho=0.8, rho_lb=0.8))
        fuzzy = FuzzyART(FuzzyARTParameters(rho=0.8))
        for x in data:
            a, b = run_input(dual, x), run_input(fuzzy, x)
            assert types(a) == types(b)
        assert len({c.cluster for c in dual.categories}) == len(fuzzy.categories)

    def test_snapshot_keeps_clusters(self, alg):
        run_input(alg, [0.2])
        run_input(alg, [0.4])
        state = alg.get_state()
        run_input(alg, [0.95])
        alg.restore_state(state)
        assert alg.clusters == {0: [0, 1]}


class TestPredict:
    def test_matches_learning_search(self, alg):
        for x in ([0.2], [0.4], [0.95], [0.25]):
            run_input(alg, x)
        probe = np.linspace(0, 1, 41).reshape(-1, 1)
        expected = []
        for x in probe:
            trial = DualVigilanceFuzzyART(alg.parameters)
            trial.restore_state(alg.get_state())
            events = run_input(trial, x)
            last = events[-1]
            if last.type == T.WEIGHTS_UPDATED:
                expected.append(last.category_id)
            elif "parent" in last.data:
                expected.append(last.data["parent"])
            else:
                expected.append(-1)
        assert alg.predict(probe).tolist() == expected


def test_runs_in_execution_engine():
    engine = ExecutionEngine(DualVigilanceFuzzyART(DualVigilanceFuzzyARTParameters(rho=0.9, rho_lb=0.7)))
    engine.start([[0.2], [0.4], [0.95]])
    engine.run_to_completion()
    assert engine.state.status == ExecutionStatus.COMPLETED
    assert engine.algorithm.clusters == {0: [0, 1], 1: [2]}
    engine.seek(2)
    assert engine.algorithm.clusters == {0: [0]}


def test_dual_vigilance_inherits_sigmoid_inputs():
    a = DualVigilanceFuzzyART(DualVigilanceFuzzyARTParameters(rho=0.9, rho_lb=0.7, sigmoid_scale=1.0))
    events = run_input(a, [-100.0, 100.0])
    assert events[-1].type == T.CATEGORY_CREATED
    assert a.predict([[-100.0, 100.0]]).tolist() == [0]
