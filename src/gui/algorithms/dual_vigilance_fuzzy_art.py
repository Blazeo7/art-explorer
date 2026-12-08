from __future__ import annotations

from art.algorithms.dual_vigilance_fuzzy_art import DualVigilanceFuzzyART, DualVigilanceFuzzyARTParameters
from gui.algorithms import dual_vigilance as dv
from gui.algorithms.fuzzy_art import FuzzyARTAdapter

_FUZZY = {spec.key: spec for spec in FuzzyARTAdapter.parameters}


class DualVigilanceFuzzyARTAdapter(dv.DualVigilanceAdapterMixin, FuzzyARTAdapter):
    """Fuzzy ART adapter plus the second vigilance and cluster wording."""

    key = "dual_vigilance_fuzzy_art"
    dual = True
    name = "Dual Vigilance Fuzzy ART"
    algorithm_class = DualVigilanceFuzzyART
    parameters_class = DualVigilanceFuzzyARTParameters
    summary = ("Fuzzy ART with two vigilances. Small boxes are chained into clusters (A, B, …), so a cluster "
               "can take any shape.")
    parameters = (
        *dv.vigilance_specs(_FUZZY["rho"], "box", upper=0.9, lower=0.8),
        _FUZZY["beta"],
        _FUZZY["alpha"],
        _FUZZY["complement_coding"],
        _FUZZY["sigmoid_center"],
        _FUZZY["sigmoid_scale"],
    )
    explanation_html = dv.explanation(name, "Brito da Silva, Elnabarawy &amp; Wunsch, 2019", "Fuzzy ART", "box")
