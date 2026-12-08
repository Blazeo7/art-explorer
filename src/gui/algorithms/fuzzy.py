"""Fuzzy ART family: formulas and geometry. Texts and parameter editors are in catalog.yaml."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from art.core.scaling import logit
from art.execution.events import Event
from gui.algorithms.search import SearchARTAdapter, fmt, fmt_vector
from gui.models import CategoryShape


class FuzzyARTAdapter(SearchARTAdapter):
    """Categories are boxes in the (complement-coded, possibly squashed) input space."""

    # ---------------------------------------------------------- event meaning

    def event_details(self, event: Event) -> str:
        t, d = event.type_name, event.data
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
