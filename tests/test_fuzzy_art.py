import numpy as np
import pytest

from art.algorithms.fuzzy_art import (
    FuzzyART,
    FuzzyARTEventType as T,
    FuzzyARTParameters,
    FuzzyARTPhase,
)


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
    return FuzzyART(FuzzyARTParameters(alpha=0.001, beta=1.0, rho=0.75))


class TestParameters:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"alpha": 0.0},
            {"alpha": -1.0},
            {"beta": 0.0},
            {"beta": 1.5},
            {"rho": -0.1},
            {"rho": 1.1},
        ],
    )
    def test_invalid_values_rejected(self, kwargs):
        with pytest.raises(ValueError):
            FuzzyARTParameters(**kwargs)

    def test_valid_defaults(self):
        p = FuzzyARTParameters()
        assert p.alpha > 0 and 0 < p.beta <= 1 and 0 <= p.rho <= 1


class TestLifecycle:
    def test_step_before_initialize_raises(self):
        with pytest.raises(RuntimeError):
            FuzzyART().step()

    def test_initialize_from_mapping(self):
        a = FuzzyART({"alpha": 0.01, "beta": 0.5, "rho": 0.6})
        assert a.parameters.rho == 0.6

    def test_initial_state_is_finished(self, alg):
        assert alg.is_finished()
        assert alg.phase == FuzzyARTPhase.IDLE.value

    def test_step_without_input_raises(self, alg):
        with pytest.raises(RuntimeError):
            alg.step()

    def test_cannot_start_input_while_processing(self, alg):
        alg.start_input([0.1, 0.2])
        with pytest.raises(RuntimeError):
            alg.start_input([0.3, 0.4])

    @pytest.mark.parametrize("bad", [[1.5, 0.2], [-0.1, 0.2], [[0.1, 0.2]], []])
    def test_invalid_input_rejected(self, alg, bad):
        with pytest.raises(ValueError):
            alg.start_input(bad)

    def test_dimension_mismatch_rejected(self, alg):
        run_input(alg, [0.1, 0.2])
        with pytest.raises(ValueError):
            alg.start_input([0.1, 0.2, 0.3])

    def test_reset_forgets_categories(self, alg):
        run_input(alg, [0.1, 0.2])
        alg.reset()
        assert alg.categories == []
        assert alg.is_finished()


class TestTransitions:
    def test_first_input_creates_category(self, alg):
        events = run_input(alg, [0.2, 0.8])
        assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_CREATED]
        assert events[0].data["choices"] == {}
        assert events[1].category_id == 0
        assert len(alg.categories) == 1
        np.testing.assert_allclose(alg.categories[0].weight, [0.2, 0.8, 0.8, 0.2])

    def test_identical_input_resonates(self, alg):
        run_input(alg, [0.2, 0.8])
        events = run_input(alg, [0.2, 0.8])
        assert types(events) == [
            T.CHOICE_CALCULATED,
            T.CATEGORY_SELECTED,
            T.VIGILANCE_TESTED,
            T.RESONANCE,
            T.WEIGHTS_UPDATED,
        ]
        assert events[2].data["passed"] is True
        assert events[2].data["match_value"] == pytest.approx(1.0)
        assert len(alg.categories) == 1

    def test_dissimilar_input_rejects_then_creates(self, alg):
        run_input(alg, [0.0, 0.0])
        events = run_input(alg, [1.0, 1.0])
        assert types(events) == [
            T.CHOICE_CALCULATED,
            T.CATEGORY_SELECTED,
            T.VIGILANCE_TESTED,
            T.CATEGORY_REJECTED,
            T.CATEGORY_CREATED,
        ]
        assert events[2].data["passed"] is False
        assert events[3].category_id == 0
        assert events[3].data["remaining_candidates"] == []
        assert events[4].category_id == 1
        assert len(alg.categories) == 2

    def test_weight_update_fast_learning(self, alg):
        run_input(alg, [0.2, 0.8])
        events = run_input(alg, [0.4, 0.6])
        vig = next(e for e in events if e.type == T.VIGILANCE_TESTED)
        assert vig.data["match_value"] == pytest.approx(0.8)
        upd = events[-1]
        assert upd.type == T.WEIGHTS_UPDATED
        np.testing.assert_allclose(upd.data["old_weight"], [0.2, 0.8, 0.8, 0.2])
        np.testing.assert_allclose(upd.data["new_weight"], [0.2, 0.6, 0.6, 0.2])
        np.testing.assert_allclose(alg.categories[0].weight, [0.2, 0.6, 0.6, 0.2])

    def test_slow_learning_with_beta(self):
        a = FuzzyART(FuzzyARTParameters(alpha=0.001, beta=0.5, rho=0.5))
        run_input(a, [0.2, 0.8])
        run_input(a, [0.4, 0.6])
        # w = 0.5 * (I ^ w) + 0.5 * w
        expected = 0.5 * np.array([0.2, 0.6, 0.6, 0.2]) + 0.5 * np.array([0.2, 0.8, 0.8, 0.2])
        np.testing.assert_allclose(a.categories[0].weight, expected)

    def test_highest_choice_category_selected(self):
        a = FuzzyART(FuzzyARTParameters(alpha=0.001, beta=1.0, rho=0.99))
        run_input(a, [0.0, 0.0])  # category 0
        run_input(a, [1.0, 1.0])  # category 1
        events = run_input(a, [0.95, 0.95])
        selected = next(e for e in events if e.type == T.CATEGORY_SELECTED)
        assert selected.category_id == 1

    def test_event_input_index_increments(self, alg):
        e1 = run_input(alg, [0.2, 0.8])
        e2 = run_input(alg, [0.2, 0.8])
        assert {e.input_index for e in e1} == {0}
        assert {e.input_index for e in e2} == {1}

    def test_without_complement_coding(self):
        a = FuzzyART(FuzzyARTParameters(complement_coding=False))
        run_input(a, [0.2, 0.8])
        assert a.categories[0].weight.shape == (2,)


class TestStateSnapshots:
    def test_get_state_is_independent(self, alg):
        run_input(alg, [0.2, 0.8])
        snap = alg.get_state()
        snap.categories[0].weight[:] = 99.0
        np.testing.assert_allclose(alg.categories[0].weight, [0.2, 0.8, 0.8, 0.2])

    def test_restore_state_roundtrip(self, alg):
        run_input(alg, [0.2, 0.8])
        snap = alg.get_state()
        run_input(alg, [1.0, 0.0])
        assert len(alg.categories) >= 1
        alg.restore_state(snap)
        assert len(alg.categories) == 1
        np.testing.assert_allclose(alg.categories[0].weight, [0.2, 0.8, 0.8, 0.2])
        assert alg.is_finished()

    def test_restore_mid_input(self, alg):
        run_input(alg, [0.2, 0.8])
        alg.start_input([0.2, 0.8])
        alg.step()  # CHOICE
        snap = alg.get_state()
        e_a = alg.step()
        alg.restore_state(snap)
        e_b = alg.step()
        assert e_a.type == e_b.type == T.CATEGORY_SELECTED

    def test_restore_wrong_type_raises(self, alg):
        with pytest.raises(TypeError):
            alg.restore_state({"not": "a state"})


class TestPredict:
    def test_no_categories_predicts_new(self, alg):
        assert alg.predict([[0.5, 0.5]]).tolist() == [-1]

    def test_matches_learning_search(self, alg):
        for x in ([0.2, 0.8], [0.8, 0.2], [0.25, 0.75]):
            run_input(alg, x)
        probe = np.array([[0.22, 0.78], [0.79, 0.21], [0.5, 0.5]])
        expected = []
        for x in probe:
            trial = FuzzyART(alg.parameters)
            trial.restore_state(alg.get_state())
            events = run_input(trial, x)
            created = events[-1].type == T.CATEGORY_CREATED
            expected.append(-1 if created else events[-1].category_id)
        assert alg.predict(probe).tolist() == expected

    def test_predict_does_not_change_state(self, alg):
        run_input(alg, [0.2, 0.8])
        before = alg.get_state()
        alg.predict(np.random.default_rng(0).uniform(size=(50, 2)))
        after = alg.get_state()
        assert len(after.categories) == len(before.categories)
        np.testing.assert_array_equal(after.categories[0].weight, before.categories[0].weight)


class TestSigmoidInputs:
    def test_unbounded_input_rejected_without_sigmoid(self, alg):
        with pytest.raises(ValueError):
            alg.start_input([5.0, -3.0])

    def test_sigmoid_squashes_inputs(self):
        a = FuzzyART(FuzzyARTParameters(sigmoid_center=10.0, sigmoid_scale=2.0))
        events = run_input(a, [10.0, 1000.0])
        weight = events[-1].data["weight"]
        np.testing.assert_allclose(weight[:2], [0.5, 1.0])
        np.testing.assert_allclose(weight[2:], [0.5, 0.0], atol=1e-12)

    def test_invalid_sigmoid_scale(self):
        with pytest.raises(ValueError):
            FuzzyARTParameters(sigmoid_scale=0.0)

    def test_predict_uses_the_same_squashing(self):
        a = FuzzyART(FuzzyARTParameters(rho=0.8, sigmoid_center=0.0, sigmoid_scale=3.0))
        for x in ([-10.0, 4.0], [12.0, -7.0], [-9.0, 5.0]):
            run_input(a, x)
        probe = np.random.default_rng(5).uniform(-20, 20, size=(60, 2))
        expected = []
        for x in probe:
            trial = FuzzyART(a.parameters)
            trial.restore_state(a.get_state())
            events = run_input(trial, x)
            expected.append(-1 if events[-1].type == T.CATEGORY_CREATED else events[-1].category_id)
        assert a.predict(probe).tolist() == expected


def test_sigmoid_logit_roundtrip():
    from art.core.scaling import logit, sigmoid

    x = np.array([-50.0, -1.0, 0.0, 2.5, 40.0])
    np.testing.assert_allclose(logit(sigmoid(x, 1.0, 4.0), 1.0, 4.0), x, rtol=1e-6, atol=1e-9)
    assert np.all((sigmoid(np.array([-1e6, 1e6])) >= 0) & (sigmoid(np.array([-1e6, 1e6])) <= 1))


def test_classify_and_evaluate_agree_with_predict():
    alg = FuzzyART(FuzzyARTParameters(rho=0.8))
    for x in ([0.2, 0.2], [0.25, 0.22], [0.9, 0.8]):
        alg.start_input(x)
        while not alg.is_finished():
            alg.step()
    probe = np.random.default_rng(0).uniform(size=(50, 2))
    winners, match = alg.classify(probe)
    choices, matches = alg.evaluate(probe)
    assert winners.tolist() == alg.predict(probe).tolist()
    assert choices.shape == matches.shape == (50, len(alg.categories))
    accepted = winners >= 0
    assert np.allclose(match[accepted], matches[accepted, winners[accepted]])
    assert np.all(match[accepted] >= 0.8) and np.all(np.isnan(match[~accepted]))
    assert FuzzyART(FuzzyARTParameters()).evaluate([[0.5, 0.5]])[0].shape == (1, 0)
