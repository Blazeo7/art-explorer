"""ARTMAP on all three families, the variant factory and labels in the engine."""

import copy
import pickle

import numpy as np
import pytest

from art.algorithms import (
    ARTMAPEventType as M,
    ARTMAPPhase,
    DualVigilanceFuzzyART,
    DualVigilanceFuzzyARTParameters,
    FuzzyART,
    FuzzyARTMAP,
    FuzzyARTMAPParameters,
    FuzzyARTParameters,
    GaussianARTMAP,
    GaussianARTMAPParameters,
    HypersphereARTMAP,
    HypersphereARTMAPParameters,
    SearchEventType as T,
    artmap,
    dual_vigilance,
)
from art.execution import ExecutionEngine, ExecutionStatus


def run_input(alg, x, label=None):
    alg.start_input(x, label)
    events = []
    while not alg.is_finished():
        events.append(alg.step())
    return events


def types(events):
    return [e.type for e in events]


# Each family is set up in 1-D so that, against one category of class 0 created at 0.2,
# 0.25 passes the baseline vigilance (match ≥ ρ̄) and 0.95 does not.
CASES = {
    "fuzzy": lambda **kw: FuzzyARTMAP(FuzzyARTMAPParameters(**{"rho": 0.5, **kw})),
    "hypersphere": lambda **kw: HypersphereARTMAP(HypersphereARTMAPParameters(**{"rho": 0.5, "r_bar": 1.0, **kw})),
    "gaussian": lambda **kw: GaussianARTMAP(GaussianARTMAPParameters(**{"rho": 0.01, "gamma": 0.1, **kw})),
}


@pytest.fixture(params=sorted(CASES))
def make(request):
    return CASES[request.param]


class TestSearch:
    def test_first_input_creates_category_with_its_class(self, make):
        alg = make()
        events = run_input(alg, [0.2], 0)
        assert types(events) == [T.CHOICE_CALCULATED, T.CATEGORY_CREATED]
        assert events[1].data["label"] == 0
        assert alg.categories[0].label == 0

    def test_same_class_resonates_after_class_check(self, make):
        alg = make()
        run_input(alg, [0.2], 0)
        events = run_input(alg, [0.25], 0)
        assert types(events) == [
            T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED,
            M.LABEL_CHECKED, T.RESONANCE, T.WEIGHTS_UPDATED,
        ]
        assert events[3].data == {"label": 0, "predicted_label": 0, "passed": True}
        assert len(alg.categories) == 1

    def test_other_class_triggers_match_tracking(self, make):
        alg = make(epsilon=0.01)
        run_input(alg, [0.2], 0)
        events = run_input(alg, [0.25], 1)
        assert types(events) == [
            T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED,
            M.LABEL_CHECKED, M.MATCH_TRACKING, T.CATEGORY_CREATED,
        ]
        check, tracking, created = events[3], events[4], events[5]
        assert check.data["passed"] is False and check.data["predicted_label"] == 0
        match = events[2].data["match_value"]
        assert tracking.data["vigilance"] == pytest.approx(match + 0.01)
        assert tracking.data["old_vigilance"] == pytest.approx(alg.parameters.rho)
        assert tracking.data["remaining_candidates"] == []
        assert alg.vigilance == pytest.approx(match + 0.01)
        assert created.data["label"] == 1 and alg.categories[1].label == 1
        assert alg.classes == {0: [0], 1: [1]}

    def test_raised_vigilance_rejects_weaker_candidates(self, make):
        alg = make()
        run_input(alg, [0.2], 0)
        run_input(alg, [0.3], 1)  # match tracking, new class-1 category at 0.3
        # 0.22 picks C0 first (class 0); as class 1 it is tracked, and C1 matches less well than C0 did
        events = run_input(alg, [0.22], 1)
        names = [e.type_name for e in events]
        assert names[:5] == ["CHOICE_CALCULATED", "CATEGORY_SELECTED", "VIGILANCE_TESTED",
                             "LABEL_CHECKED", "MATCH_TRACKING"]
        assert events[1].category_id == 0
        assert names[5:] == ["CATEGORY_SELECTED", "VIGILANCE_TESTED", "CATEGORY_REJECTED", "CATEGORY_CREATED"]
        assert events[7].data["vigilance"] == pytest.approx(events[4].data["vigilance"])

    def test_vigilance_restarts_at_baseline_for_each_input(self, make):
        alg = make()
        run_input(alg, [0.2], 0)
        run_input(alg, [0.25], 1)
        alg.start_input([0.2], 0)
        assert alg.vigilance == alg.parameters.rho

    def test_failed_match_test_is_a_plain_reset(self, make):
        alg = make()
        run_input(alg, [0.2], 0)
        events = run_input(alg, [0.95], 0)
        assert types(events) == [
            T.CHOICE_CALCULATED, T.CATEGORY_SELECTED, T.VIGILANCE_TESTED,
            T.CATEGORY_REJECTED, T.CATEGORY_CREATED,
        ]
        assert events[4].data["label"] == 0


class TestPrediction:
    def test_unlabeled_input_is_classified_without_learning(self, make):
        alg = make()
        run_input(alg, [0.2], 0)
        run_input(alg, [0.8], 1)
        before = alg.get_state().categories
        events = run_input(alg, [0.75])
        assert types(events) == [T.CHOICE_CALCULATED, M.CLASS_PREDICTED]
        assert events[1].category_id == 1 and events[1].data["predicted_label"] == 1
        assert events[1].data["choice_value"] == pytest.approx(events[0].data["choices"][1])
        after = alg.get_state().categories
        assert len(after) == 2
        for a, b in zip(before, after):
            np.testing.assert_array_equal(alg._weight(a), alg._weight(b))

    def test_unlabeled_input_without_categories(self, make):
        alg = make()
        events = run_input(alg, [0.5])
        assert types(events) == [T.CHOICE_CALCULATED, M.CLASS_PREDICTED]
        assert events[1].category_id is None and events[1].data["predicted_label"] is None
        assert alg.categories == []

    def test_phase_after_choice_for_unlabeled_input(self, make):
        alg = make()
        run_input(alg, [0.2], 0)
        alg.start_input([0.3])
        alg.step()
        assert alg.phase == ARTMAPPhase.PREDICTION.value

    def test_predict_assigns_every_point(self, make):
        alg = make()
        run_input(alg, [0.2], 0)
        run_input(alg, [0.8], 1)
        far = np.array([[0.0], [0.3], [0.7], [1.0]])
        winners, match = alg.classify(far)
        assert (winners >= 0).all() and np.isfinite(match).all()
        np.testing.assert_array_equal(alg.predict_labels(far), [0, 0, 1, 1])

    def test_predict_labels_before_training(self, make):
        np.testing.assert_array_equal(make().predict_labels([[0.1], [0.9]]), [-1, -1])

    def test_prediction_agrees_with_stepping(self, make):
        alg = make()
        rng = np.random.default_rng(0)
        for x in rng.uniform(0, 1, size=(12, 1)):
            run_input(alg, x, int(x[0] > 0.5))
        probes = rng.uniform(0, 1, size=(10, 1))
        predicted = alg.predict(probes)
        for x, winner in zip(probes, predicted):
            events = run_input(alg, x)
            assert events[-1].category_id == winner


class TestParameters:
    def test_defaults(self):
        assert FuzzyARTMAPParameters().epsilon == 0.001
        assert FuzzyARTMAPParameters().rho == 0.0
        assert GaussianARTMAPParameters().rho == 0.01

    @pytest.mark.parametrize("epsilon", [-0.1, 1.5])
    def test_invalid_epsilon(self, epsilon):
        with pytest.raises(ValueError):
            FuzzyARTMAPParameters(epsilon=epsilon)

    def test_base_validation_still_runs(self):
        with pytest.raises(ValueError):
            HypersphereARTMAPParameters(rho=2.0)

    def test_parameters_subclass_the_base(self):
        assert issubclass(FuzzyARTMAPParameters, FuzzyARTParameters)
        assert isinstance(FuzzyARTMAP(), FuzzyART)

    def test_mapping_parameters(self):
        alg = FuzzyARTMAP({"rho": 0.3, "epsilon": 0.05})
        assert alg.parameters.epsilon == 0.05


class TestFactory:
    def test_names_and_defaults(self):
        assert FuzzyARTMAP.__name__ == "FuzzyARTMAP"
        assert DualVigilanceFuzzyART.__name__ == "DualVigilanceFuzzyART"
        assert DualVigilanceFuzzyARTParameters().rho_lb == 0.8

    def test_parameters_and_state_survive_copy_and_pickle(self):
        params = FuzzyARTMAPParameters(rho=0.4)
        assert pickle.loads(pickle.dumps(params)) == params
        alg = FuzzyARTMAP(params)
        run_input(alg, [0.2, 0.3], 0)
        state = copy.deepcopy(alg.get_state())
        assert type(state) is FuzzyARTMAP.state_class and state.vigilance == 0.4

    def test_custom_defaults(self):
        cls = artmap(FuzzyART, rho=0.6, epsilon=0.02)
        assert cls.parameters_class().rho == 0.6 and cls.parameters_class().epsilon == 0.02

    def test_unknown_default_rejected(self):
        with pytest.raises(TypeError):
            artmap(FuzzyART, nonsense=1.0)

    def test_required_default(self):
        with pytest.raises(TypeError):
            dual_vigilance(FuzzyART, rho=0.9)  # rho_lb has no default of its own


class TestEngineLabels:
    def test_labels_reach_the_algorithm(self):
        engine = ExecutionEngine(FuzzyARTMAP(FuzzyARTMAPParameters(rho=0.5)))
        engine.start([[0.2], [0.25], [0.3]], labels=[0, 1, None])
        engine.run_to_completion()
        assert engine.state.status == ExecutionStatus.COMPLETED
        names = [e.type_name for e in engine.events]
        assert "MATCH_TRACKING" in names and names[-1] == "CLASS_PREDICTED"
        assert engine.labels == [0, 1, None]

    def test_negative_or_nan_label_means_unlabeled(self):
        engine = ExecutionEngine(FuzzyART(FuzzyARTParameters()))
        engine.start([[0.1], [0.2], [0.3]], labels=[-1, float("nan"), 2.0])
        assert engine.labels == [None, None, 2]

    def test_label_count_must_match(self):
        engine = ExecutionEngine(FuzzyART(FuzzyARTParameters()))
        with pytest.raises(ValueError):
            engine.start([[0.1], [0.2]], labels=[0])

    def test_edits_keep_labels_in_step(self):
        engine = ExecutionEngine(FuzzyARTMAP(FuzzyARTMAPParameters()))
        engine.start([[0.1], [0.5]], labels=[0, 1])
        assert engine.add_sample([0.9], 2) == 2
        engine.move_sample(2, 0)
        assert engine.labels == [2, 0, 1]
        engine.remove_sample(1)
        assert engine.labels == [2, 1]
        engine.run_to_completion()
        assert [c.label for c in engine.algorithm.categories] == [2, 1]

    def test_unsupervised_algorithm_ignores_labels(self):
        engine = ExecutionEngine(FuzzyART(FuzzyARTParameters(rho=0.5)))
        engine.start([[0.2], [0.25]], labels=[0, 1])
        engine.run_to_completion()
        assert len(engine.algorithm.categories) == 1
        assert engine.algorithm.categories[0].label is None
