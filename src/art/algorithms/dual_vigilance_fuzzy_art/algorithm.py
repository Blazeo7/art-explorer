from __future__ import annotations

from art.algorithms.dual_vigilance import DualVigilanceMixin, DualVigilancePhase
from art.algorithms.dual_vigilance_fuzzy_art.parameters import DualVigilanceFuzzyARTParameters
from art.algorithms.fuzzy_art.algorithm import FuzzyART

__all__ = ["DualVigilanceFuzzyART", "DualVigilancePhase"]


class DualVigilanceFuzzyART(DualVigilanceMixin, FuzzyART):
    """Dual Vigilance Fuzzy ART (Brito da Silva, Elnabarawy & Wunsch, 2019).

    Fuzzy ART whose boxes are grouped into clusters (see DualVigilanceMixin),
    so one cluster can consist of several boxes and take an arbitrary shape.
    """

    parameters_class = DualVigilanceFuzzyARTParameters
