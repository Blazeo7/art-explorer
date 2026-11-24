from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from art.algorithms.dual_vigilance_fuzzy_art.parameters import DualVigilanceFuzzyARTParameters
from art.algorithms.fuzzy_art import events as ev
from art.algorithms.fuzzy_art.algorithm import FuzzyART, FuzzyARTPhase
from art.core.functions import match_function
from art.execution.events import Event


class DualVigilancePhase(str, Enum):
    """Phase added on top of FuzzyARTPhase."""

    EXTENSION = "EXTENSION"  # candidate failed ρ_ub but passed ρ_lb: grow its cluster


class DualVigilanceFuzzyART(FuzzyART):
    """Dual Vigilance Fuzzy ART (Brito da Silva, Elnabarawy & Wunsch, 2019).

    Fuzzy ART whose categories are grouped into clusters, so one cluster can
    consist of several boxes and take an arbitrary shape. The candidate J
    chosen by the usual Fuzzy ART search is tested against two vigilances:

    * match ≥ ρ_ub: resonance, J learns the input (plain Fuzzy ART);
    * ρ_lb ≤ match < ρ_ub: a new category w = I is created in J's cluster;
    * match < ρ_lb: J is reset and the search continues.

    When every category is reset, a new category in a new cluster is created.
    Only the vigilance step and category creation differ from FuzzyART; the
    event types are the same (VIGILANCE_TESTED and CATEGORY_CREATED carry
    extra data: `lower_vigilance`/`passed_lower` and `cluster`/`parent`).
    """

    parameters_class = DualVigilanceFuzzyARTParameters

    @property
    def clusters(self) -> Dict[int, List[int]]:
        """Cluster label → ids of its categories."""
        result: Dict[int, List[int]] = {}
        for c in self._state.categories:
            result.setdefault(c.cluster, []).append(c.id)
        return result

    # ------------------------------------------------------------------ hooks

    def _handlers(self) -> Dict[Any, Callable[[], Event]]:
        handlers = super()._handlers()
        handlers[DualVigilancePhase.EXTENSION] = self._step_extension
        return handlers

    def _acceptance_threshold(self) -> float:
        return self._parameters.rho_lb

    def _create_unmatched_category(self) -> Event:
        clusters = [c.cluster for c in self._state.categories if c.cluster is not None]
        return self._create_category(cluster=max(clusters, default=-1) + 1)

    # -------------------------------------------------------------- transitions

    def _step_vigilance(self) -> Event:
        s, p = self._state, self._parameters
        category = self._category(s.selected_id)
        s.match_value = match_function(s.coded_input, category.weight)
        passed_upper = s.match_value >= p.rho
        passed_lower = s.match_value >= p.rho_lb
        if passed_upper:
            s.phase = FuzzyARTPhase.RESONANCE
        elif passed_lower:
            s.phase = DualVigilancePhase.EXTENSION
        else:
            s.phase = FuzzyARTPhase.REJECTION
        return ev.vigilance_tested(
            s.input_index, category.id, s.match_value, p.rho, passed_upper,
            lower_vigilance=p.rho_lb, passed_lower=passed_lower,
        )

    def _step_extension(self) -> Event:
        s = self._state
        parent = self._category(s.selected_id)
        return self._create_category(cluster=parent.cluster, parent=parent.id, match_value=s.match_value)

    def cluster_of(self, category_id: int) -> Optional[int]:
        return self._category(category_id).cluster
