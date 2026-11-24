import math

import numpy as np
import pytest

from art.algorithms.gaussian_art import (
    GaussianART,
    GaussianARTEventType as T,
    GaussianCategory,
    GaussianARTParameters,
    GaussianARTPhase,
)
from art.core.gaussian import gaussian_choice, gaussian_match, gaussian_update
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
    return GaussianART(GaussianARTParameters(rho=0.1, gamma=0.1))


class TestParameters:
    @pytest.mark.parametrize("kwargs", [{"rho": -0.1}, {"rho": 1.1}, {"gamma": 0.0}, {"gamma": -1.0}])
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            GaussianARTParameters(**kwargs)

    def test_initialize_from_mapping(self):
        assert GaussianART({"rho": 0.2, "gamma": 0.05}).parameters.gamma == 0.05


class TestFunctions:
    def test_match_is_one_at_mean_and_decays(self):
        mean, std = np.array([0.5, 0.5]), np.array([0.1, 0.1])
        assert gaussian_match(mean, mean, std) == pytest.approx(1.0)
        # one standard deviation away in one dimension
        assert gaussian_match(np.array([0.6, 0.5]), mean, std) == pytest.approx(math.exp(-0.5))

    def test_choice_is_log_likelihood_plus_log_prior(self):
        mean, std = np.array([0.0]), np.array([1.0])
        expected = -0.5 * 1.0 - 0.0 - 0.5 * math.log(2 * math.pi) + math.log(0.25)
        assert gaussian_choice(np.array([1.0]), mean, std, 0.25) == pytest.approx(expected)

    def test_update_is_running_mean_and_std(self):
        mean, std, n = gaussian_update(np.array([0.4, 0.2]), np.array([0.2, 0.2]), np.array([0.1, 0.1]), 1)
        assert n == 2
        np.testing.assert_allclose(mean, [0.3, 0.2])
        np.testing.assert_allclose(std, np.sqrt(0.5 * 0.01 + 0.5 * np.array([0.01, 0.0])))


class TestTransitions:
    def test_first_input_creates_category(self, alg):
        events = run_input(alg, [0.2, 0.8])
        assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_CREATED]
        g = alg.gaussians[0]
        np.testing.assert_allclose(g.mean, [0.2, 0.8])
        np.testing.assert_allclose(g.std, [0.1, 0.1])
        assert g.count == 1
        np.testing.assert_allclose(alg.categories[0].weight, [0.2, 0.8, 0.1, 0.1, 1.0])

    def test_close_input_resonates_and_learns(self, alg):
        run_input(alg, [0.2, 0.8])
        events = run_input(alg, [0.25, 0.8])
        assert types(events) == [
            T.CHOICE_CALCULATED,
            T.CATEGORY_SELECTED,
            T.VIGILANCE_TESTED,
            T.RESONANCE,
            T.WEIGHTS_UPDATED,
        ]
        g = alg.gaussians[0]
        assert g.count == 2
        np.testing.assert_allclose(g.mean, [0.225, 0.8])
        assert events[-1].data["count"] == 2

    def test_distant_input_rejects_then_creates(self, alg):
        run_input(alg, [0.2, 0.8])
        events = run_input(alg, [0.9, 0.1])
        assert types(events) == [
            T.CHOICE_CALCULATED,
            T.CATEGORY_SELECTED,
            T.VIGILANCE_TESTED,
            T.CATEGORY_REJECTED,
            T.CATEGORY_CREATED,
        ]
        assert len(alg.gaussians) == 2
        assert alg.phase == GaussianARTPhase.FINISHED.value

    def test_prior_favours_larger_category(self):
        a = GaussianART(GaussianARTParameters(rho=0.0, gamma=0.1))
        state = a.get_state()
        # same spread, probe equidistant: only the prior n_j / Σn differs
        state.gaussians = [
            GaussianCategory(0, [0.3, 0.5], [0.1, 0.1], 3),
            GaussianCategory(1, [0.7, 0.5], [0.1, 0.1], 1),
        ]
        a.restore_state(state)
        events = run_input(a, [0.5, 0.5])
        assert events[1].type == T.CATEGORY_SELECTED and events[1].category_id == 0
        assert events[0].data["choices"][0] - events[0].data["choices"][1] == pytest.approx(math.log(3))

    def test_dimension_mismatch_rejected(self, alg):
        run_input(alg, [0.2, 0.8])
        with pytest.raises(ValueError):
            alg.start_input([0.1, 0.2, 0.3])

    def test_restore_mid_input(self, alg):
        run_input(alg, [0.2, 0.8])
        alg.start_input([0.25, 0.8])
        alg.step()
        snapshot = alg.get_state()
        rest = [alg.step() for _ in range(4)]
        alg.restore_state(snapshot)
        again = [alg.step() for _ in range(4)]
        assert [e.to_dict() for e in rest] == [e.to_dict() for e in again]


class TestPredict:
    def test_no_categories_predicts_new(self, alg):
        assert alg.predict([[0.5, 0.5]]).tolist() == [-1]

    def test_matches_learning_search(self, alg):
        for x in ([0.2, 0.8], [0.8, 0.2], [0.25, 0.75], [0.5, 0.5], [0.22, 0.82]):
            run_input(alg, x)
        probe = np.random.default_rng(2).uniform(size=(80, 2))
        expected = []
        for x in probe:
            trial = GaussianART(alg.parameters)
            trial.restore_state(alg.get_state())
            events = run_input(trial, x)
            expected.append(-1 if events[-1].type == T.CATEGORY_CREATED else events[-1].category_id)
        assert alg.predict(probe).tolist() == expected


def test_runs_in_execution_engine():
    engine = ExecutionEngine(GaussianART(GaussianARTParameters(rho=0.1, gamma=0.1)))
    engine.start([[0.2, 0.8], [0.22, 0.79], [0.9, 0.1]])
    events = engine.run_to_completion()
    assert engine.state.status == ExecutionStatus.COMPLETED
    assert len(engine.algorithm.categories) == 2
    assert len(events) == 2 + 5 + 5
    engine.seek(2)
    assert len(engine.algorithm.categories) == 1
