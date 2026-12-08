from __future__ import annotations

import math
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from art.algorithms.gaussian_art import GaussianART, GaussianARTParameters
from art.execution.events import Event
from gui.algorithms.base import ParameterSpec, format_point
from gui.algorithms.search import SearchARTAdapter, fmt, fmt_vector
from gui.models import CategoryShape

_MIN_RHO = 1e-6  # ρ = 0 accepts everywhere; draw the ellipse as if ρ were tiny


def vigilance_scale(rho: float) -> float:
    """How many standard deviations from the mean the match test still passes: sqrt(-2 ln ρ)."""
    return math.sqrt(-2.0 * math.log(min(max(rho, _MIN_RHO), 1.0)))


class GaussianARTAdapter(SearchARTAdapter):
    key = "gaussian_art"
    family = "Gaussian ART"
    icon = "gaussian"
    name = "Gaussian ART"
    region_noun = "ellipse"
    algorithm_class = GaussianART
    parameters_class = GaussianARTParameters
    summary = ("Unsupervised clustering. Each category is a Gaussian (a mean and a spread); "
               "the ellipse shows where it still accepts points.")
    parameters = (
        ParameterSpec(
            "rho", "Vigilance", "ρ",
            "Minimum likelihood a point needs to join a category. Higher → more, smaller ellipses. "
            "Typical values are small (0.001–0.1).",
            default=0.01, minimum=0.0, maximum=1.0, step=0.005, decimals=3,
        ),
        ParameterSpec(
            "gamma", "Initial spread", "γ",
            "Standard deviation of a brand-new category. Larger → new categories start broad.",
            default=0.1, minimum=0.005, maximum=0.5, step=0.005, decimals=3,
        ),
    )
    explanation_html = """
<h3>Gaussian ART in a nutshell</h3>
<p>Gaussian ART (Williamson, 1996) is an Adaptive Resonance Theory network in which every category is
a <b>Gaussian</b> (a bell curve): it has a <b>mean</b> (its centre), a <b>spread</b> σ in each direction
and a count of how many points it has learned. It learns from one point at a time and keeps what it
learned before.</p>
<p>For every new point the network does the following:</p>
<ol>
<li><b>Compare</b>: every category computes a <i>choice value</i> T: how <i>probable</i> the point is
under that Gaussian, weighted by how many points the category already has (a Bayesian score,
log p(x|j) + log P(j)). Values are logarithms, so they are usually negative; higher is better.</li>
<li><b>Pick best</b>: the most probable category becomes the candidate.</li>
<li><b>Match test</b>: the point must lie close enough to the candidate's mean, measured in standard
deviations: the <i>match value</i> exp(−½·distance²) must reach the <b>vigilance ρ</b>. The
<b>ellipse</b> drawn for each category is exactly the area where this test passes.</li>
<li><b>Reject</b>: if it fails, the candidate is switched off for this point and the next best category
is tried.</li>
<li><b>Resonance &amp; Learn</b>: if it passes, the category updates its running mean and spread to include
the point. If <i>no</i> category passes, a <b>new category</b> is created at the point with spread γ.</li>
</ol>
<p>Unlike boxes and circles, a Gaussian can also <i>shrink</i>: when its points turn out to lie close
together, its spread gets smaller.</p>
<p>Tip: click any point and use <i>Replay decision</i> to see step by step why it ended up in its category.</p>
"""

    # ------------------------------------------------------------- creation

    def create(self) -> GaussianART:
        return self.algorithm_class()

    def build_parameters(self, values: Mapping[str, Any], unbounded: bool = False) -> GaussianARTParameters:
        defaults = self.default_values()
        merged = {**defaults, **{k: v for k, v in values.items() if k in defaults}}
        return self.parameters_class(**{k: float(v) for k, v in merged.items()})

    # ---------------------------------------------------------- event meaning

    def describe_learning(self, event: Event) -> str:
        n = event.data.get("count")
        suffix = f" (now {n} points)" if n is not None else ""
        return f"C{event.category_id} learns: its mean moves toward the point and its spread adapts{suffix}"

    def event_details(self, event: Event) -> str:
        t, d = event.type_name, event.data
        try:
            if t == "CHOICE_CALCULATED":
                lines = [f"T(C{k}) = log p(x|C{k}) + log P(C{k}) = {fmt(v)}" for k, v in d.get("choices", {}).items()]
                return "\n".join(lines[:20]) or "No committed categories"
            if t == "VIGILANCE_TESTED":
                return (f"match = exp(−½ Σ ((x − μ)/σ)²) = {fmt(d['match_value'])}\n"
                        f"vigilance ρ = {fmt(d['vigilance'])}")
            if t == "WEIGHTS_UPDATED":
                return (f"n = {d['count']}\n"
                        f"μ_new = (1 − 1/n)μ + x/n: {fmt_vector(d['old_mean'])} → {fmt_vector(d['new_mean'])}\n"
                        f"σ_new = √((1 − 1/n)σ² + (x − μ_new)²/n): "
                        f"{fmt_vector(d['old_std'])} → {fmt_vector(d['new_std'])}")
            if t == "CATEGORY_CREATED":
                return f"μ = x = {fmt_vector(d['mean'])}, σ = γ = {fmt_vector(d['std'])}, n = 1"
        except (KeyError, TypeError, ValueError):
            pass
        return super().event_details(event)

    # -------------------------------------------------------------- geometry

    def category_shape(self, weight: np.ndarray, n_dims: int, parameters: Any) -> Optional[CategoryShape]:
        if len(weight) != 2 * n_dims + 1:
            return None
        mean, std = weight[:n_dims], weight[n_dims : 2 * n_dims]
        return CategoryShape.ellipse(mean, std * vigilance_scale(getattr(parameters, "rho", 0.0)))

    def category_details(self, category, n_dims: int) -> List[Tuple[str, str]]:
        weight = category.weight
        if len(weight) != 2 * n_dims + 1:
            return super().category_details(category, n_dims)
        return [
            ("Mean μ", format_point(weight[:n_dims], n_dims)),
            ("Spread σ", format_point(weight[n_dims : 2 * n_dims], n_dims)),
            ("Learned n", str(int(round(weight[-1])))),
        ]

    def describe_category(self, category, n_dims: int) -> str:
        weight = category.weight
        text = f"C{category.id} · {category.n_points} point{'s' if category.n_points != 1 else ''}"
        if len(weight) == 2 * n_dims + 1:
            shown = min(n_dims, 3)
            more = ", …" if n_dims > 3 else ""
            mean = ", ".join(f"{v:.2f}" for v in weight[:shown]) + more
            std = ", ".join(f"{v:.3f}" for v in weight[n_dims : n_dims + shown]) + more
            text += f" · mean ({mean}) · σ ({std})"
        return text
