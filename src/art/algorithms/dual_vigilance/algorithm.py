from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from art.algorithms.search_art import SearchPhase
from art.algorithms.search_art import events as ev
from art.execution.events import Event


class DualVigilancePhase(str, Enum):
    """Phase added on top of SearchPhase."""

    EXTENSION = "EXTENSION"  # candidate failed ρ_ub but passed ρ_lb: grow its cluster


def validate_lower_vigilance(rho: float, rho_lb: float) -> None:
    if not 0.0 <= rho_lb <= rho:
        raise ValueError(f"rho_lb must be in [0, rho] = [0, {rho}], got {rho_lb}")


class DualVigilanceMixin:
    """Dual vigilance (Brito da Silva, Elnabarawy & Wunsch, 2019) for any SearchART.

    Mix it in before a SearchART variant (`class X(DualVigilanceMixin, FuzzyART)`).
    Categories are grouped into clusters, so one cluster can consist of several
    categories and take an arbitrary shape. The candidate J chosen by the
    variant's usual search is tested against two vigilances:

    * match ≥ ρ_ub: resonance, J learns the input (the plain variant);
    * ρ_lb ≤ match < ρ_ub: a new category for the input is created in J's cluster;
    * match < ρ_lb: J is reset and the search continues.

    When every category is reset, a new category in a new cluster is created.
    The parameters must have `rho` (ρ_ub) and `rho_lb`, and the variant's
    records a `cluster` attribute set from `_new_category(..., cluster)`.
    The event types are the plain ones; VIGILANCE_TESTED and CATEGORY_CREATED
    carry extra data (`lower_vigilance`/`passed_lower` and `cluster`/`parent`).
    """

    @property
    def clusters(self) -> Dict[int, List[int]]:
        """Cluster label → ids of its categories."""
        result: Dict[int, List[int]] = {}
        for c in self._state.categories:
            result.setdefault(c.cluster, []).append(c.id)
        return result

    def cluster_of(self, category_id: int) -> Optional[int]:
        return self._category(category_id).cluster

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
        s.match_value = self._match(s.selected_id)
        passed_upper = s.match_value >= p.rho
        passed_lower = s.match_value >= p.rho_lb
        if passed_upper:
            s.phase = SearchPhase.RESONANCE
        elif passed_lower:
            s.phase = DualVigilancePhase.EXTENSION
        else:
            s.phase = SearchPhase.REJECTION
        return ev.vigilance_tested(
            s.input_index, s.selected_id, s.match_value, p.rho, passed_upper,
            lower_vigilance=p.rho_lb, passed_lower=passed_lower,
        )

    def _step_extension(self) -> Event:
        s = self._state
        parent = self._category(s.selected_id)
        return self._create_category(cluster=parent.cluster, parent=parent.id, match_value=s.match_value)
