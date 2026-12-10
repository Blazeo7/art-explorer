from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from art.algorithms.search import SearchPhase, extend
from art.execution.events import Event


class ARTMAPPhase(str, Enum):
    """Phases added on top of SearchPhase."""

    LABEL_CHECK = "LABEL_CHECK"        # candidate passed the match test: does its class agree?
    MATCH_TRACKING = "MATCH_TRACKING"  # it does not: raise the vigilance just above its match
    PREDICTION = "PREDICTION"          # unlabeled input: report the best category's class


class ARTMAPEventType(str, Enum):
    LABEL_CHECKED = "LABEL_CHECKED"
    MATCH_TRACKING = "MATCH_TRACKING"
    CLASS_PREDICTED = "CLASS_PREDICTED"


def label_checked(input_index: int, category_id: int, label: int, predicted: Optional[int]) -> Event:
    return Event(ARTMAPEventType.LABEL_CHECKED, input_index, category_id,
                 {"label": label, "predicted_label": predicted, "passed": predicted == label})


def match_tracking(input_index: int, category_id: int, match_value: float, old_vigilance: float,
                   vigilance: float, epsilon: float, remaining: List[int]) -> Event:
    return Event(ARTMAPEventType.MATCH_TRACKING, input_index, category_id, {
        "match_value": match_value, "old_vigilance": old_vigilance, "vigilance": vigilance,
        "epsilon": epsilon, "remaining_candidates": list(remaining),
    })


def class_predicted(input_index: int, category_id: Optional[int], predicted: Optional[int],
                    choice_value: Optional[float], match_value: Optional[float]) -> Event:
    return Event(ARTMAPEventType.CLASS_PREDICTED, input_index, category_id, {
        "predicted_label": predicted, "choice_value": choice_value, "match_value": match_value,
    })


class ARTMAPMixin:
    """Simplified ARTMAP (Carpenter, Grossberg & Reynolds, 1991) for any SearchART.

    Supervised: every category maps to one class (the *map field*), the class
    of the input that created it. A labeled input runs the variant's usual
    search, plus a class check once a candidate J passes the match test:

    * J's class equals the input's: resonance, J learns the input;
    * it differs: *match tracking*. The vigilance rises to J's match + ε for
      the rest of this input, J is reset and the search continues, so only a
      category that fits the input more closely can still win.

    When every category is reset, a new category with the input's class is
    created. The vigilance starts each input at the baseline `rho` (ρ̄).
    An unlabeled input is only classified: it gets the class of the category
    with the highest choice value (no match test, no learning).
    predict() works the same way, so every point of the space gets a class.

    New event types: LABEL_CHECKED (`label`, `predicted_label`, `passed`),
    MATCH_TRACKING (`match_value`, `old_vigilance`, `vigilance`, `epsilon`,
    `remaining_candidates`) and CLASS_PREDICTED (`predicted_label`,
    `choice_value`, `match_value`); CATEGORY_CREATED carries `label`.

    Build a variant with `artmap(FuzzyART, rho=..., epsilon=...)`.
    """

    parameter_fields = {"epsilon": (float, 0.001)}  # match tracking step ε, in [0, 1]
    state_fields = {"vigilance": (Optional[float], None)}  # vigilance in force for the current input

    @staticmethod
    def check_parameters(params: Any) -> None:
        if not 0.0 <= params.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {params.epsilon}")

    # ---------------------------------------------------------------- queries

    @property
    def classes(self) -> Dict[int, List[int]]:
        """Class label → ids of the categories mapped to it."""
        result: Dict[int, List[int]] = {}
        for c in self._state.categories:
            result.setdefault(c.label, []).append(c.id)
        return result

    def label_of(self, category_id: int) -> Optional[int]:
        return self._category(category_id).label

    @property
    def vigilance(self) -> Optional[float]:
        """Vigilance in force for the current input (raised by match tracking)."""
        return self._state.vigilance

    def predict_labels(self, inputs: Any) -> np.ndarray:
        """Class of each input (-1 while there are no categories)."""
        winners = self.predict(inputs)
        labels = np.array([-1 if c.label is None else c.label for c in self._state.categories] + [-1])
        return labels[winners]  # winner -1 picks the trailing -1

    # ------------------------------------------------------------------ hooks

    def start_input(self, input_vector: Any, label: Optional[int] = None) -> None:
        super().start_input(input_vector, label)
        self._state.vigilance = self._parameters.rho

    def _vigilance(self) -> float:
        v = self._state.vigilance
        return self._parameters.rho if v is None else v

    def _prediction_threshold(self) -> float:
        return -np.inf

    def _handlers(self) -> Dict[Any, Callable[[], Event]]:
        handlers = super()._handlers()
        handlers[ARTMAPPhase.LABEL_CHECK] = self._step_label_check
        handlers[ARTMAPPhase.MATCH_TRACKING] = self._step_match_tracking
        handlers[ARTMAPPhase.PREDICTION] = self._step_prediction
        return handlers

    def _phase_after_vigilance(self) -> Any:
        return ARTMAPPhase.LABEL_CHECK

    def _create_unmatched_category(self) -> Event:
        return self._create_category(label=self._state.label)

    # -------------------------------------------------------------- transitions

    def _step_choice(self) -> Event:
        event = super()._step_choice()
        if self._state.label is None:
            self._state.phase = ARTMAPPhase.PREDICTION
        return event

    def _step_label_check(self) -> Event:
        s = self._state
        predicted = self._category(s.selected_id).label
        s.phase = SearchPhase.RESONANCE if predicted == s.label else ARTMAPPhase.MATCH_TRACKING
        return label_checked(s.input_index, s.selected_id, s.label, predicted)

    def _step_match_tracking(self) -> Event:
        s, eps = self._state, self._parameters.epsilon
        old = self._vigilance()
        s.vigilance = s.match_value + eps
        rejected = self._reject_selected()
        return match_tracking(s.input_index, rejected, s.match_value, old, s.vigilance, eps, self._remaining())

    def _step_prediction(self) -> Event:
        s = self._state
        s.phase = SearchPhase.FINISHED
        if not s.choices:
            return class_predicted(s.input_index, None, None, None, None)
        winner = max(s.choices, key=lambda cid: (s.choices[cid], -cid))  # ties: lowest id, as in SELECTION
        s.selected_id = winner
        s.match_value = self._match(winner)
        return class_predicted(s.input_index, winner, self._category(winner).label,
                               s.choices[winner], s.match_value)


def artmap(base: type, **defaults: Any) -> type:
    """`<Base>MAP` (FuzzyART → FuzzyARTMAP): the SearchART variant `base` with an ARTMAP map field.

    `rho` becomes the baseline vigilance ρ̄; `epsilon` is the match tracking step.
    """
    return extend(base, ARTMAPMixin, f"{base.__name__}MAP", **defaults)
