from __future__ import annotations

from art.algorithms.dual_vigilance_gaussian_art import DualVigilanceGaussianART, DualVigilanceGaussianARTParameters
from gui.algorithms import dual_vigilance as dv
from gui.algorithms.gaussian_art import GaussianARTAdapter

_GAUSSIAN = {spec.key: spec for spec in GaussianARTAdapter.parameters}


class DualVigilanceGaussianARTAdapter(dv.DualVigilanceAdapterMixin, GaussianARTAdapter):
    """Gaussian ART adapter plus the second vigilance and cluster wording."""

    key = "dual_vigilance_gaussian_art"
    name = "Dual Vigilance Gaussian ART"
    algorithm_class = DualVigilanceGaussianART
    parameters_class = DualVigilanceGaussianARTParameters
    summary = ("Gaussian ART with two vigilances. Small ellipses are chained into clusters (A, B, …), so a "
               "cluster can take any shape.")
    parameters = (
        *dv.vigilance_specs(_GAUSSIAN["rho"], "ellipse", upper=0.1, lower=0.01),
        _GAUSSIAN["gamma"],
    )
    explanation_html = dv.explanation(
        name, "the dual vigilance scheme of Brito da Silva, Elnabarawy &amp; Wunsch, 2019", "Gaussian ART",
        "ellipse",
        "<p>The match value is the likelihood exp(−½·distance²), with the distance measured in standard "
        "deviations. Each <b>ellipse</b> drawn is the area where the upper test (ρ_ub) passes. The area where "
        "only the lower test passes is wider, and a point there starts a new ellipse in the same cluster. "
        "Turn on <i>Regions</i> to see how far each cluster reaches.</p>",
    )
