from __future__ import annotations

from art.algorithms.dual_vigilance_hypersphere_art import (
    DualVigilanceHypersphereART,
    DualVigilanceHypersphereARTParameters,
)
from gui.algorithms import dual_vigilance as dv
from gui.algorithms.hypersphere_art import HypersphereARTAdapter

_HYPERSPHERE = {spec.key: spec for spec in HypersphereARTAdapter.parameters}


class DualVigilanceHypersphereARTAdapter(dv.DualVigilanceAdapterMixin, HypersphereARTAdapter):
    """Hypersphere ART adapter plus the second vigilance and cluster wording."""

    key = "dual_vigilance_hypersphere_art"
    name = "Dual Vigilance Hypersphere ART"
    algorithm_class = DualVigilanceHypersphereART
    parameters_class = DualVigilanceHypersphereARTParameters
    summary = ("Hypersphere ART with two vigilances. Small circles are chained into clusters (A, B, …), so a "
               "cluster can take any shape.")
    parameters = (
        *dv.vigilance_specs(_HYPERSPHERE["rho"], "circle", upper=0.9, lower=0.8),
        _HYPERSPHERE["beta"],
        _HYPERSPHERE["alpha"],
        _HYPERSPHERE["r_bar"],
    )
    explanation_html = dv.explanation(
        name, "the dual vigilance scheme of Brito da Silva, Elnabarawy &amp; Wunsch, 2019", "Hypersphere ART",
        "circle",
        "<p>The match value is 1 − max(R, distance)/R̄, so a point passes ρ_lb if it lies within "
        "(1 − ρ_lb)·R̄ of the candidate's centre. No single circle grows beyond radius "
        "(1 − ρ_ub)·R̄; larger shapes are built from several circles of one cluster.</p>",
    )
