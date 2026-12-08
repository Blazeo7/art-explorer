from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

import numpy as np

from art.algorithms.fuzzy_art import FuzzyART, FuzzyARTParameters
from art.execution.events import Event
from art.core.scaling import logit
from gui.algorithms.base import ParameterSpec
from gui.algorithms.search import SearchARTAdapter, fmt, fmt_vector
from gui.models import CategoryShape


class FuzzyARTAdapter(SearchARTAdapter):
    key = "fuzzy_art"
    family = "Fuzzy ART"
    icon = "box"
    name = "Fuzzy ART"
    region_noun = "box"
    algorithm_class = FuzzyART
    parameters_class = FuzzyARTParameters
    summary = "Unsupervised clustering. Each category is a box that grows to cover the points it accepts."
    parameters = (
        ParameterSpec(
            "rho", "Vigilance", "ρ",
            "How similar a point must be to join a category. Higher → more, smaller boxes.",
            default=0.75, minimum=0.0, maximum=1.0, step=0.01, decimals=2,
        ),
        ParameterSpec(
            "beta", "Learning rate", "β",
            "How far a box moves toward each point it accepts. 1 = instantly.",
            default=1.0, minimum=0.01, maximum=1.0, step=0.01, decimals=2,
        ),
        ParameterSpec(
            "alpha", "Choice parameter", "α",
            "Small tie-breaker. Smaller values prefer categories that already fit tightly.",
            default=0.001, minimum=0.0001, maximum=1000.0, step=0.001, decimals=4, log=True,
        ),
        ParameterSpec(
            "complement_coding", "Complement coding", "",
            "Present each point as (x, 1 − x), so every category becomes a box.",
            kind="bool", default=True,
        ),
        ParameterSpec(
            "sigmoid_center", "Sigmoid centre", "c",
            "Unbounded mode: each coordinate is squashed into (0, 1) by σ((x − c) / s). c maps to 0.5.",
            default=0.5, minimum=-1e6, maximum=1e6, step=0.1, decimals=3, slider=False, unbounded_only=True,
        ),
        ParameterSpec(
            "sigmoid_scale", "Sigmoid scale", "s",
            "Unbounded mode: how far from c values still spread out. Points much further than a few s "
            "from c get squashed together.",
            default=0.25, minimum=0.001, maximum=1e6, step=0.05, decimals=3, slider=False, unbounded_only=True,
        ),
    )
    explanation_html = """
<h3>Fuzzy ART in a nutshell</h3>
<p>Fuzzy ART (Adaptive Resonance Theory) groups points into <b>categories</b> without being told
the answers. It sees the points one at a time and learns continuously, yet it does not forget what
it learned before. That is the <i>stability–plasticity</i> balance ART is known for.</p>
<p>With <b>complement coding</b> each category is a <b>box</b> in the plane. For every new point the
network does the following:</p>
<ol>
<li><b>Compare</b>: every category computes a <i>choice value</i> T, i.e. how well it fits the point.
Small, tight boxes that already contain the point score highest.</li>
<li><b>Pick best</b>: the category with the largest T becomes the candidate.</li>
<li><b>Match test</b>: the candidate is accepted only if the point is similar enough, meaning its
<i>match value</i> must reach the <b>vigilance ρ</b>. Put simply, the box must not grow too big.</li>
<li><b>Reject</b>: if it fails, the candidate is switched off for this point and the next best category
is tried.</li>
<li><b>Resonance &amp; Learn</b>: if it passes, the category learns. Its box grows just enough to include
the point. If <i>no</i> category passes, a <b>new category</b> is created around the point.</li>
</ol>
<p><b>Vigilance ρ</b> is the most important knob. Low vigilance gives few, broad categories; high
vigilance gives many, specific ones.</p>
<p><b>Unbounded mode:</b> Fuzzy ART needs values in [0, 1]. When the plot is unbounded, every coordinate
is first squashed by a <i>sigmoid</i> σ((x − c)/s), an S-shaped curve that maps all numbers into (0, 1).
Close to the centre c distances are kept; far away they are compressed, so the boxes, drawn back in the
original coordinates, become wider the further they are from c.</p>
<p>Tip: click any point and use <i>Replay decision</i> to see step by step why it ended up in its category.</p>
"""

    # ------------------------------------------------------------- creation

    def create(self) -> FuzzyART:
        return self.algorithm_class()

    def build_parameters(self, values: Mapping[str, Any], unbounded: bool = False) -> FuzzyARTParameters:
        merged = {**self.default_values(), **values}
        kwargs = {
            spec.key: bool(merged[spec.key]) if spec.kind == "bool" else float(merged[spec.key])
            for spec in self.parameters
            if unbounded or not spec.unbounded_only
        }
        return self.parameters_class(**kwargs)

    # ---------------------------------------------------------- event meaning

    def event_details(self, event: Event) -> str:
        t, c, d = event.type_name, event.category_id, event.data
        try:
            if t == "CHOICE_CALCULATED":
                lines = [f"T(C{k}) = |I ∧ w| / (α + |w|) = {fmt(v)}" for k, v in d.get("choices", {}).items()]
                return "\n".join(lines[:20]) or "No committed categories"
            if t == "VIGILANCE_TESTED":
                return f"match = |I ∧ w| / |I| = {fmt(d['match_value'])}\nvigilance ρ = {fmt(d['vigilance'])}"
            if t == "WEIGHTS_UPDATED":
                return (f"w_new = β(I ∧ w) + (1 − β)w, β = {d['beta']}\n"
                        f"old: {fmt_vector(d['old_weight'])}\nnew: {fmt_vector(d['new_weight'])}")
            if t == "CATEGORY_CREATED":
                return f"w = I = {fmt_vector(d['weight'])}"
        except (KeyError, TypeError, ValueError):
            pass
        return super().event_details(event)

    # -------------------------------------------------------------- geometry

    def category_shape(self, weight: np.ndarray, n_dims: int, parameters: Any) -> Optional[CategoryShape]:
        if not getattr(parameters, "complement_coding", False) or len(weight) != 2 * n_dims:
            return None
        lower = np.asarray(weight[:n_dims], dtype=float)
        upper = 1.0 - np.asarray(weight[n_dims:], dtype=float)
        if getattr(parameters, "sigmoid_scale", None) is not None:
            # σ is increasing per coordinate, so the box in (0, 1) maps back to a box in raw coordinates
            c, s = parameters.sigmoid_center, parameters.sigmoid_scale
            lower, upper = logit(lower, c, s), logit(upper, c, s)
        return CategoryShape.box(lower, upper)

    def input_vector(self, x: np.ndarray, parameters: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if parameters is not None:
            x = parameters.squash(x)
        if getattr(parameters, "complement_coding", False):
            return np.concatenate([x, 1.0 - x])
        return x

    def input_labels(self, n_dims: int, parameters: Any) -> List[str]:
        squashed = getattr(parameters, "sigmoid_scale", None) is not None
        labels = [f"σ(x{i + 1})" if squashed else f"x{i + 1}" for i in range(n_dims)]
        if getattr(parameters, "complement_coding", False):
            labels += [f"1−{label}" for label in labels]
        return labels

    def category_details(self, category, n_dims: int) -> List[Tuple[str, str]]:
        rows = super().category_details(category, n_dims)
        if category.shape is not None:
            lo, hi = category.shape.lower, category.shape.upper
            for i in range(min(n_dims, 3)):
                rows.append((f"x{i + 1} range", f"{lo[i]:.3f} – {hi[i]:.3f}"))
            if n_dims > 3:
                rows.append(("", f"… {n_dims - 3} more dimensions"))
        return rows

    def describe_category(self, category, n_dims: int) -> str:
        text = f"C{category.id} · {category.n_points} point{'s' if category.n_points != 1 else ''}"
        if category.shape is not None:
            lo, hi = category.shape.lower, category.shape.upper
            spans = [f"x{i + 1} {lo[i]:.2f}–{hi[i]:.2f}" for i in range(min(n_dims, 3))]
            more = " …" if n_dims > 3 else ""
            mid = ", ".join(f"{v:.2f}" for v in category.shape.midpoint[:3])
            text += f" · centre ({mid}{more}) · box " + ", ".join(spans) + more
        return text
