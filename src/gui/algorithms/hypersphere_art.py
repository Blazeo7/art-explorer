from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from art.algorithms.hypersphere_art import HypersphereART, HypersphereARTParameters
from art.execution.events import Event
from gui.algorithms.base import ParameterSpec
from gui.algorithms.search import SearchARTAdapter, fmt, fmt_vector
from gui.models import CategoryShape


class HypersphereARTAdapter(SearchARTAdapter):
    key = "hypersphere_art"
    family = "Hypersphere ART"
    icon = "circle"
    name = "Hypersphere ART"
    region_noun = "circle"
    algorithm_class = HypersphereART
    parameters_class = HypersphereARTParameters
    summary = "Unsupervised clustering. Each category is a circle (hypersphere) that grows to cover its points."
    parameters = (
        ParameterSpec(
            "rho", "Vigilance", "ρ",
            "How similar a point must be to join a category. Higher → more, smaller circles.",
            default=0.75, minimum=0.0, maximum=1.0, step=0.01, decimals=2,
        ),
        ParameterSpec(
            "beta", "Learning rate", "β",
            "How far a circle moves and grows toward each point it accepts. 1 = instantly.",
            default=1.0, minimum=0.01, maximum=1.0, step=0.01, decimals=2,
        ),
        ParameterSpec(
            "alpha", "Choice parameter", "α",
            "Small tie-breaker. Smaller values prefer categories that already fit tightly.",
            default=0.001, minimum=0.0001, maximum=1000.0, step=0.001, decimals=4, log=True,
        ),
        ParameterSpec(
            "r_bar", "Radial extent", "R̄",
            "Size of the whole input space. A circle may grow to radius (1 − ρ)·R̄. "
            "Auto = half the diagonal of the unit square; set it yourself for unbounded data.",
            default=0.0, minimum=0.0, maximum=10.0, step=0.05, decimals=3, slider=False, special_text="auto",
        ),
    )
    explanation_html = """
<h3>Hypersphere ART in a nutshell</h3>
<p>Hypersphere ART (Anagnostopoulos &amp; Georgiopoulos, 2000) is an Adaptive Resonance Theory network
that groups points into <b>categories</b> without being told the answers. It learns from one point at a
time and keeps what it learned before.</p>
<p>Each category is a <b>circle</b> (a <i>hypersphere</i> in more dimensions) with a centre and a radius.
The whole input space has a fixed size, the <b>radial extent R̄</b>. For every new point the network
does the following:</p>
<ol>
<li><b>Compare</b>: every category computes a <i>choice value</i> T. Circles that already contain the
point, or are close to it, score highest.</li>
<li><b>Pick best</b>: the category with the largest T becomes the candidate.</li>
<li><b>Match test</b>: the candidate is accepted only if, after including the point, its circle would
still be small enough. The <i>match value</i> 1 − max(R, distance)/R̄ must reach the
<b>vigilance ρ</b>, so no circle can grow beyond radius (1 − ρ)·R̄.</li>
<li><b>Reject</b>: if it fails, the candidate is switched off for this point and the next best category
is tried.</li>
<li><b>Resonance &amp; Learn</b>: if it passes, the circle shifts and grows just enough to include the point.
If <i>no</i> category passes, a <b>new category</b> is created: a circle of radius 0 at the point.</li>
</ol>
<p>Compared with Fuzzy ART's boxes, circles do not depend on the orientation of the axes and need no
complement coding.</p>
<p>Tip: click any point and use <i>Replay decision</i> to see step by step why it ended up in its category.</p>
"""

    # ------------------------------------------------------------- creation

    def create(self) -> HypersphereART:
        return self.algorithm_class()

    def build_parameters(self, values: Mapping[str, Any], unbounded: bool = False) -> HypersphereARTParameters:
        defaults = self.default_values()
        merged = {**defaults, **{k: v for k, v in values.items() if k in defaults}}
        kwargs = {k: float(v) for k, v in merged.items()}
        kwargs["r_bar"] = kwargs["r_bar"] if kwargs["r_bar"] > 0.0 else None  # 0 = auto
        return self.parameters_class(**kwargs)

    # ---------------------------------------------------------- event meaning

    def event_details(self, event: Event) -> str:
        t, d = event.type_name, event.data
        try:
            if t == "CHOICE_CALCULATED":
                lines = [f"T(C{k}) = (R̄ − max(R, ‖x − m‖)) / (R̄ − R + α) = {fmt(v)}"
                         for k, v in d.get("choices", {}).items()]
                return "\n".join(lines[:20]) or "No committed categories"
            if t == "VIGILANCE_TESTED":
                return (f"match = 1 − max(R, ‖x − m‖) / R̄ = {fmt(d['match_value'])}\n"
                        f"vigilance ρ = {fmt(d['vigilance'])}")
            if t == "WEIGHTS_UPDATED":
                return (f"R_new = R + β/2 · (max(R, d) − R)\n"
                        f"m_new = m + β/2 · (x − m)(1 − min(R, d)/d), β = {d['beta']}\n"
                        f"centre: {fmt_vector(d['old_center'])} → {fmt_vector(d['new_center'])}\n"
                        f"radius: {fmt(d['old_radius'])} → {fmt(d['new_radius'])}")
            if t == "CATEGORY_CREATED":
                return f"m = x = {fmt_vector(d['center'])}, R = 0"
        except (KeyError, TypeError, ValueError):
            pass
        return super().event_details(event)

    # -------------------------------------------------------------- geometry

    def category_shape(self, weight: np.ndarray, n_dims: int, parameters: Any) -> Optional[CategoryShape]:
        if len(weight) != n_dims + 1:
            return None
        return CategoryShape.sphere(weight[:n_dims], float(weight[n_dims]))

    def category_details(self, category, n_dims: int) -> List[Tuple[str, str]]:
        rows = super().category_details(category, n_dims)
        if category.shape is not None:
            rows.append(("Radius", f"{category.shape.radius:.3f}"))
        return rows

    def describe_category(self, category, n_dims: int) -> str:
        text = f"C{category.id} · {category.n_points} point{'s' if category.n_points != 1 else ''}"
        shape = category.shape
        if shape is not None and shape.center is not None:
            center = ", ".join(f"{v:.2f}" for v in shape.center[:3]) + (", …" if n_dims > 3 else "")
            text += f" · centre ({center}) · radius {shape.radius:.3f}"
        return text
