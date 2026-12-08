"""Hypersphere ART family: formulas and geometry. Texts and parameter editors are in catalog.yaml."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from art.execution.events import Event
from gui.algorithms.search import SearchARTAdapter, fmt, fmt_vector
from gui.models import CategoryShape


class HypersphereARTAdapter(SearchARTAdapter):
    """Categories are hyperspheres (circles) on the raw input."""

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

    def match_region(self, weight: np.ndarray, n_dims: int, parameters: Any,
                     threshold: float) -> Optional[CategoryShape]:
        # match = 1 − max(R, d)/R̄ ≥ threshold  ⇔  d ≤ (1 − threshold)·R̄  (as long as R stays below that)
        if parameters is None or len(weight) != n_dims + 1:
            return None
        return CategoryShape.sphere(weight[:n_dims], (1.0 - threshold) * parameters.radial_extent(n_dims))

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
