"""Gaussian ART family: formulas and geometry. Texts and parameter editors are in catalog.yaml."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import numpy as np

from art.execution.events import Event
from gui.algorithms.base import format_point
from gui.algorithms.search import SearchARTAdapter, fmt, fmt_vector
from gui.models import CategoryShape

_MIN_RHO = 1e-6  # ρ = 0 accepts everywhere; draw the ellipse as if ρ were tiny


def vigilance_scale(rho: float) -> float:
    """How many standard deviations from the mean the match test still passes: sqrt(-2 ln ρ)."""
    return math.sqrt(-2.0 * math.log(min(max(rho, _MIN_RHO), 1.0)))


class GaussianARTAdapter(SearchARTAdapter):
    """Categories are axis-aligned Gaussians, drawn as the ellipse where the match test passes."""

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
        return self.match_region(weight, n_dims, parameters, getattr(parameters, "rho", 0.0))

    def match_region(self, weight: np.ndarray, n_dims: int, parameters: Any,
                     threshold: float) -> Optional[CategoryShape]:
        # exp(−½ q) ≥ threshold  ⇔  q ≤ −2 ln threshold: an ellipse of semi-axes σ·sqrt(−2 ln threshold)
        if len(weight) != 2 * n_dims + 1:
            return None
        mean, std = weight[:n_dims], weight[n_dims : 2 * n_dims]
        return CategoryShape.ellipse(mean, std * vigilance_scale(threshold))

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
