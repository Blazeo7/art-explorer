"""Dual vigilance on Hypersphere and Gaussian ART (the Fuzzy variant has its own file)."""

import numpy as np
import pytest

from art.algorithms.dual_vigilance import DualVigilancePhase
from art.algorithms.dual_vigilance_gaussian_art import DualVigilanceGaussianART, DualVigilanceGaussianARTParameters
from art.algorithms.dual_vigilance_hypersphere_art import (
    DualVigilanceHypersphereART,
    DualVigilanceHypersphereARTParameters,
)
from art.algorithms.gaussian_art import GaussianART, GaussianARTParameters
from art.algorithms.hypersphere_art import HypersphereART, HypersphereARTParameters
from art.algorithms.search_art import SearchEventType as T
from art.execution import ExecutionEngine, ExecutionStatus

# Each case is set up so that, against a single category created at 0.2 in 1-D,
# 0.25 resonates, 0.4 only passes the lower vigilance and 0.95 fails both.
#   Hypersphere (R̄ = 1): match = 1 - |x - 0.2|
#   Gaussian (γ = 0.1):  match = exp(-½ ((x - 0.2) / 0.1)²)
CASES = {
    "hypersphere": (
        DualVigilanceHypersphereART,
        lambda **kw: DualVigilanceHypersphereARTParameters(**{"r_bar": 1.0, **kw}),
        dict(rho=0.9, rho_lb=0.7),
        lambda rho: HypersphereART(HypersphereARTParameters(rho=rho, r_bar=1.0)),
    ),
    "gaussian": (
        DualVigilanceGaussianART,
        lambda **kw: DualVigilanceGaussianARTParameters(**{"gamma": 0.1, **kw}),
        dict(rho=0.5, rho_lb=0.05),
        lambda rho: GaussianART(GaussianARTParameters(rho=rho, gamma=0.1)),
    ),
}


@pytest.fixture(params=list(CASES))
def case(request):
    return CASES[request.param]


@pytest.fixture
def alg(case):
    cls, params, vigilances, _ = case
    return cls(params(**vigilances))


def run_input(alg, x):
    alg.start_input(x)
    events = []
    while not alg.is_finished():
        events.append(alg.step())
    return events


def types(events):
    return [e.type for e in events]


@pytest.mark.parametrize("params_class", [DualVigilanceHypersphereARTParameters, DualVigilanceGaussianARTParameters])
def test_lower_vigilance_must_not_exceed_upper(params_class):
    with pytest.raises(ValueError):
        params_class(rho=0.3, rho_lb=0.4)


def test_rejects_plain_parameters():
    with pytest.raises(TypeError):
        DualVigilanceHypersphereART(HypersphereARTParameters())
    with pytest.raises(TypeError):
        DualVigilanceGaussianART(GaussianARTParameters())


def test_first_input_starts_cluster_zero(alg):
    events = run_input(alg, [0.2])
    assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_CREATED]
    assert events[-1].data["cluster"] == 0
    assert alg.categories[0].cluster == 0


def test_passing_upper_vigilance_learns(alg):
    run_input(alg, [0.2])
    events = run_input(alg, [0.25])
    assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED, T.RESONANCE,
                             T.WEIGHTS_UPDATED]
    assert events[2].data["passed"] is True and events[2].data["passed_lower"] is True
    assert len(alg.categories) == 1


def test_passing_only_lower_vigilance_extends_cluster(alg):
    run_input(alg, [0.2])
    alg.start_input([0.4])
    events = [alg.step() for _ in range(3)]
    assert alg.phase == DualVigilancePhase.EXTENSION.value
    events.append(alg.step())
    assert alg.is_finished()
    assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED, T.CATEGORY_CREATED]
    assert events[2].data["passed"] is False and events[2].data["passed_lower"] is True
    assert events[3].data["cluster"] == 0 and events[3].data["parent"] == 0
    assert alg.clusters == {0: [0, 1]}
    assert [c.cluster for c in alg.categories] == [0, 0]


def test_failing_both_vigilances_creates_new_cluster(alg):
    run_input(alg, [0.2])
    events = run_input(alg, [0.95])
    assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED,
                             T.CATEGORY_REJECTED, T.CATEGORY_CREATED]
    assert events[3].data["vigilance"] == alg.parameters.rho_lb, "reset is decided by the lower vigilance"
    assert events[-1].data["cluster"] == 1 and "parent" not in events[-1].data


def test_equal_vigilances_behave_like_plain_variant(case):
    cls, params, _, plain = case
    data = np.random.default_rng(4).uniform(size=(40, 2))
    dual, single = cls(params(rho=0.3, rho_lb=0.3)), plain(0.3)
    for x in data:
        assert types(run_input(dual, x)) == types(run_input(single, x))
    assert len(dual.clusters) == len(single.categories)


def test_predict_matches_learning_search(alg):
    for x in ([0.2], [0.4], [0.95], [0.25]):
        run_input(alg, x)
    probe = np.linspace(0, 1, 41).reshape(-1, 1)
    expected = []
    for x in probe:
        trial = type(alg)(alg.parameters)
        trial.restore_state(alg.get_state())
        last = run_input(trial, x)[-1]
        if last.type == T.WEIGHTS_UPDATED:
            expected.append(last.category_id)
        elif "parent" in last.data:
            expected.append(last.data["parent"])
        else:
            expected.append(-1)
    assert alg.predict(probe).tolist() == expected


def test_runs_in_execution_engine_and_seeks(alg):
    engine = ExecutionEngine(alg)
    engine.start([[0.2], [0.4], [0.95]])
    engine.run_to_completion()
    assert engine.state.status == ExecutionStatus.COMPLETED
    assert engine.algorithm.clusters == {0: [0, 1], 1: [2]}
    engine.seek(2)
    assert engine.algorithm.clusters == {0: [0]}
