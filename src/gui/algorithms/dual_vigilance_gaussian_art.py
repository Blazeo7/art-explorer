from __future__ import annotations

from typing import Any, Optional

import numpy as np

from art.algorithms.dual_vigilance_gaussian_art import DualVigilanceGaussianART, DualVigilanceGaussianARTParameters
from gui.algorithms import dual_vigilance as dv
from gui.algorithms.gaussian_art import GaussianARTAdapter, vigilance_scale
from gui.models import CategoryShape

_GAUSSIAN = {spec.key: spec for spec in GaussianARTAdapter.parameters}


class DualVigilanceGaussianARTAdapter(dv.DualVigilanceAdapterMixin, GaussianARTAdapter):
    """Gaussian ART adapter plus the second vigilance and cluster wording."""

    key = "dual_vigilance_gaussian_art"
    dual = True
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
        "deviations. Each <b>ellipse</b> drawn is the area where the upper test (ρ_ub) passes; the wider "
        "<b>dotted ellipse</b> around it is where the lower test (ρ_lb) passes. A point between the two starts a new "
        "ellipse in the same cluster. Turn on <i>Regions</i> to see how far each cluster reaches.</p>",
    )

    def reach_shape(self, weight: np.ndarray, n_dims: int, parameters: Any) -> Optional[CategoryShape]:
        # exp(−½ q) ≥ ρ_lb  ⇔  q ≤ −2 ln ρ_lb: the category's ellipse scaled to the lower vigilance
        if parameters is None or len(weight) != 2 * n_dims + 1:
            return None
        mean, std = weight[:n_dims], weight[n_dims : 2 * n_dims]
        return CategoryShape.ellipse(mean, std * vigilance_scale(parameters.rho_lb))
