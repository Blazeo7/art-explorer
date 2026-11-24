import math

import numpy as np
import pytest

from art.algorithms.hypersphere_art import (
    HypersphereART,
    HypersphereARTEventType as T,
    HypersphereARTParameters,
    HypersphereARTPhase,
)
from art.core.hypersphere import hypersphere_choice, hypersphere_match, hypersphere_update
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
    # R̄ = 1, so a category may grow to radius (1 - rho) * R̄ = 0.25
    return HypersphereART(HypersphereARTParameters(alpha=0.001, beta=1.0, rho=0.75, r_bar=1.0))


class TestParameters:
    @pytest.mark.parametrize(
        "kwargs",
        [{"alpha": 0.0}, {"beta": 0.0}, {"beta": 1.5}, {"rho": -0.1}, {"rho": 1.1}, {"r_bar": 0.0}, {"r_bar": -1.0}],
    )
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            HypersphereARTParameters(**kwargs)

    def test_auto_radial_extent_is_half_unit_diagonal(self):
        assert HypersphereARTParameters().radial_extent(2) == pytest.approx(math.sqrt(2) / 2)
        assert HypersphereARTParameters(r_bar=3.0).radial_extent(2) == 3.0

    def test_auto_radial_extent_fixed_by_first_input(self):
        a = HypersphereART(HypersphereARTParameters())
        run_input(a, [0.1, 0.2, 0.3, 0.4])
        assert a.radial_extent == pytest.approx(1.0)


class TestFunctions:
    def test_choice_and_match_inside_sphere(self):
        center, radius = np.array([0.5, 0.5]), 0.2
        x = np.array([0.55, 0.5])  # inside: max(R, d) = R
        assert hypersphere_match(x, center, radius, 1.0) == pytest.approx(0.8)
        assert hypersphere_choice(x, center, radius, 1.0, 0.0) == pytest.approx(1.0)

    def test_fast_learning_gives_enclosing_sphere(self):
        center, radius = np.array([0.0, 0.0]), 0.1
        x = np.array([0.5, 0.0])
        new_center, new_radius = hypersphere_update(x, center, radius, 1.0)
        # smallest sphere containing the old sphere (reaching -0.1) and x (0.5)
        assert new_radius == pytest.approx(0.3)
        np.testing.assert_allclose(new_center, [0.2, 0.0])

    def test_update_with_point_at_center(self):
        new_center, new_radius = hypersphere_update(np.array([0.3, 0.3]), np.array([0.3, 0.3]), 0.1, 1.0)
        np.testing.assert_allclose(new_center, [0.3, 0.3])
        assert new_radius == pytest.approx(0.1)

    def test_point_inside_sphere_changes_nothing(self):
        new_center, new_radius = hypersphere_update(np.array([0.35, 0.3]), np.array([0.3, 0.3]), 0.1, 1.0)
        np.testing.assert_allclose(new_center, [0.3, 0.3])
        assert new_radius == pytest.approx(0.1)


class TestTransitions:
    def test_first_input_creates_category(self, alg):
        events = run_input(alg, [0.2, 0.8])
        assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_CREATED]
        sphere = alg.spheres[0]
        np.testing.assert_allclose(sphere.center, [0.2, 0.8])
        assert sphere.radius == 0.0
        np.testing.assert_allclose(alg.categories[0].weight, [0.2, 0.8, 0.0])

    def test_close_input_resonates_and_learns(self, alg):
        run_input(alg, [0.2, 0.8])
        events = run_input(alg, [0.3, 0.8])
        assert types(events) == [
            T.CHOICE_CALCULATED,
            T.CATEGORY_SELECTED,
            T.VIGILANCE_TESTED,
            T.RESONANCE,
            T.WEIGHTS_UPDATED,
        ]
        assert events[2].data["passed"] is True
        sphere = alg.spheres[0]
        np.testing.assert_allclose(sphere.center, [0.25, 0.8])
        assert sphere.radius == pytest.approx(0.05)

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
        assert len(alg.spheres) == 2
        assert alg.phase == HypersphereARTPhase.FINISHED.value

    def test_slow_learning(self):
        a = HypersphereART(HypersphereARTParameters(beta=0.5, rho=0.5, r_bar=1.0))
        run_input(a, [0.2, 0.2])
        run_input(a, [0.4, 0.2])
        sphere = a.spheres[0]
        assert sphere.radius == pytest.approx(0.05)
        np.testing.assert_allclose(sphere.center, [0.25, 0.2])

    def test_radius_never_exceeds_vigilance_bound(self, alg):
        rng = np.random.default_rng(0)
        for x in rng.uniform(size=(80, 2)):
            run_input(alg, x)
        assert all(h.radius <= (1 - 0.75) * 1.0 + 1e-12 for h in alg.spheres)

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
        for x in ([0.2, 0.8], [0.8, 0.2], [0.3, 0.75], [0.5, 0.5]):
            run_input(alg, x)
        probe = np.random.default_rng(1).uniform(size=(60, 2))
        expected = []
        for x in probe:
            trial = HypersphereART(alg.parameters)
            trial.restore_state(alg.get_state())
            events = run_input(trial, x)
            expected.append(-1 if events[-1].type == T.CATEGORY_CREATED else events[-1].category_id)
        assert alg.predict(probe).tolist() == expected


def test_runs_in_execution_engine():
    engine = ExecutionEngine(HypersphereART(HypersphereARTParameters(rho=0.8)))
    engine.start([[0.2, 0.8], [0.22, 0.79], [0.9, 0.1]])
    events = engine.run_to_completion()
    assert engine.state.status == ExecutionStatus.COMPLETED
    assert len(engine.algorithm.categories) == 2
    engine.seek(2)
    assert len(engine.algorithm.categories) == 1
    assert len(events) == 2 + 5 + 5
