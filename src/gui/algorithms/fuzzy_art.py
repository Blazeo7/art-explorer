from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from art.algorithms.fuzzy_art import FuzzyART, FuzzyARTParameters
from art.execution.events import Event
from gui.algorithms.base import AlgorithmAdapter, ParameterSpec, PhaseSpec, StoryLine

_PHASE_OF = {
    "CHOICE_CALCULATED": "CHOICE",
    "CATEGORY_SELECTED": "SELECTION",
    "VIGILANCE_TESTED": "VIGILANCE",
    "CATEGORY_REJECTED": "REJECTION",
    "RESONANCE": "RESONANCE",
    "WEIGHTS_UPDATED": "LEARNING",
    "CATEGORY_CREATED": "LEARNING",
}


def _f(value: float) -> str:
    return f"{float(value):.3f}"


def _vec(values, limit: int = 8) -> str:
    values = list(values)
    shown = ", ".join(f"{float(v):.3f}" for v in values[:limit])
    return f"[{shown}{', …' if len(values) > limit else ''}]"


class FuzzyARTAdapter(AlgorithmAdapter):
    key = "fuzzy_art"
    name = "Fuzzy ART"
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
            default=0.001, minimum=0.0001, maximum=10.0, step=0.001, decimals=4, slider=False,
        ),
        ParameterSpec(
            "complement_coding", "Complement coding", "",
            "Present each point as (x, 1 − x), so every category becomes a box.",
            kind="bool", default=True,
        ),
    )
    phases = (
        PhaseSpec("CHOICE", "Compare", "Every category computes how well it fits the point (choice value T)."),
        PhaseSpec("SELECTION", "Pick best", "The category with the highest T becomes the candidate."),
        PhaseSpec("VIGILANCE", "Match test", "Is the point similar enough to the candidate? It must reach match ≥ ρ."),
        PhaseSpec("REJECTION", "Reject",
                  "The candidate failed the match test. Search continues with the next best.", "rejected"),
        PhaseSpec("RESONANCE", "Resonate", "The candidate passed. Network and point 'resonate'.", "resonant"),
        PhaseSpec("LEARNING", "Learn",
                  "The winning category adapts its weights (or a new category is created).", "resonant"),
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
<p>Tip: click any point and use <i>Replay decision</i> to see step by step why it ended up in its category.</p>
"""

    # ------------------------------------------------------------- creation

    def create(self) -> FuzzyART:
        return FuzzyART()

    def build_parameters(self, values: Mapping[str, Any]) -> FuzzyARTParameters:
        defaults = self.default_values()
        merged = {**defaults, **{k: v for k, v in values.items() if k in defaults}}
        return FuzzyARTParameters(
            alpha=float(merged["alpha"]),
            beta=float(merged["beta"]),
            rho=float(merged["rho"]),
            complement_coding=bool(merged["complement_coding"]),
        )

    # ---------------------------------------------------------- event meaning

    def assignment(self, event: Event) -> Optional[int]:
        if event.type_name in ("WEIGHTS_UPDATED", "CATEGORY_CREATED"):
            return event.category_id
        return None

    def event_phase(self, event: Event) -> Optional[str]:
        return _PHASE_OF.get(event.type_name)

    def describe_event(self, event: Event) -> str:
        t, c, d = event.type_name, event.category_id, event.data
        try:
            if t == "CHOICE_CALCULATED":
                choices = d.get("choices", {})
                if not choices:
                    return "No categories exist yet, so there is nothing to compare with"
                ranked = sorted(choices.items(), key=lambda kv: -kv[1])
                text = ", ".join(f"C{k} {_f(v)}" for k, v in ranked[:4])
                more = f" … (+{len(ranked) - 4})" if len(ranked) > 4 else ""
                noun = "category" if len(ranked) == 1 else "categories"
                return f"Compared with {len(ranked)} {noun}. Choice T: {text}{more}"
            if t == "CATEGORY_SELECTED":
                return f"C{c} is the best remaining candidate (T = {_f(d['choice_value'])})"
            if t == "VIGILANCE_TESTED":
                if d["passed"]:
                    return f"Match test: {_f(d['match_value'])} ≥ ρ {_f(d['vigilance'])}, so C{c} is similar enough"
                return f"Match test: {_f(d['match_value'])} < ρ {_f(d['vigilance'])}, so C{c} is not similar enough"
            if t == "CATEGORY_REJECTED":
                left = len(d.get("remaining_candidates", []))
                rest = f"{left} candidate{'s' if left != 1 else ''} left" if left else "no candidates left"
                return f"C{c} rejected for this point ({rest})"
            if t == "RESONANCE":
                return f"Resonance: C{c} accepts the point"
            if t == "WEIGHTS_UPDATED":
                if float(d.get("beta", 1.0)) >= 1.0:
                    return f"C{c} learns: its box grows to include the point"
                return f"C{c} learns: its weights move toward the point (β = {d['beta']})"
            if t == "CATEGORY_CREATED":
                if c == 0:
                    return "First point, so new category C0 is created around it"
                return f"No category fits, so new category C{c} is created around the point"
        except (KeyError, TypeError, ValueError):
            pass
        return super().event_details(event).replace("\n", ", ")

    def event_details(self, event: Event) -> str:
        t, c, d = event.type_name, event.category_id, event.data
        try:
            if t == "CHOICE_CALCULATED":
                lines = [f"T(C{k}) = |I ∧ w| / (α + |w|) = {_f(v)}" for k, v in d.get("choices", {}).items()]
                return "\n".join(lines[:20]) or "No committed categories"
            if t == "VIGILANCE_TESTED":
                return f"match = |I ∧ w| / |I| = {_f(d['match_value'])}\nvigilance ρ = {_f(d['vigilance'])}"
            if t == "WEIGHTS_UPDATED":
                return (f"w_new = β(I ∧ w) + (1 − β)w, β = {d['beta']}\n"
                        f"old: {_vec(d['old_weight'])}\nnew: {_vec(d['new_weight'])}")
            if t == "CATEGORY_CREATED":
                return f"w = I = {_vec(d['weight'])}"
        except (KeyError, TypeError, ValueError):
            pass
        return super().event_details(event)

    def category_states(self, events: Sequence[Event]) -> Dict[int, str]:
        states: Dict[int, str] = {}
        for e in events:
            if e.category_id is None:
                continue
            if e.type_name == "CATEGORY_REJECTED":
                states[e.category_id] = "rejected"
            elif e.type_name in ("CATEGORY_SELECTED", "VIGILANCE_TESTED"):
                states[e.category_id] = "active"
            elif e.type_name in ("RESONANCE", "WEIGHTS_UPDATED", "CATEGORY_CREATED"):
                states[e.category_id] = "resonant"
        return states

    def category_notes(self, events: Sequence[Event]) -> Dict[int, str]:
        notes: Dict[int, str] = {}
        for e in events:
            if e.type_name == "CHOICE_CALCULATED":
                for cid, value in e.data.get("choices", {}).items():
                    notes[int(cid)] = f"T {float(value):.2f}"
            elif e.type_name == "VIGILANCE_TESTED" and e.category_id is not None:
                mark = "≥" if e.data.get("passed") else "<"
                notes[e.category_id] = f"M {float(e.data['match_value']):.2f} {mark} ρ"
            elif e.type_name == "CATEGORY_CREATED" and e.category_id is not None:
                notes[e.category_id] = "new"
        return notes

    def decision_story(self, events: Sequence[Event]) -> List[StoryLine]:
        lines: List[StoryLine] = []
        for e in events:
            t, c, d = e.type_name, e.category_id, e.data
            if t == "CHOICE_CALCULATED":
                n = len(d.get("choices", {}))
                text = "No categories yet" if n == 0 else f"Compared with {n} categor{'y' if n == 1 else 'ies'}"
                lines.append(StoryLine(text, "neutral", e.step))
            elif t == "VIGILANCE_TESTED":
                ok = bool(d.get("passed"))
                mark = "≥" if ok else "<"
                verdict = "accepted" if ok else "rejected"
                lines.append(StoryLine(
                    f"Tried C{c}: match {_f(d['match_value'])} {mark} ρ {_f(d['vigilance'])}, {verdict}",
                    "resonant" if ok else "rejected", e.step,
                ))
            elif t == "WEIGHTS_UPDATED":
                lines.append(StoryLine(f"C{c} learned the point", "resonant", e.step))
            elif t == "CATEGORY_CREATED":
                reason = "First point" if c == 0 else "Nothing fitted"
                lines.append(StoryLine(f"{reason}, so new category C{c} was created", "resonant", e.step))
        return lines

    def match_value(self, events: Sequence[Event]) -> Optional[float]:
        for e in reversed(events):
            if e.type_name == "CATEGORY_CREATED":
                return 1.0
            if e.type_name in ("VIGILANCE_TESTED", "RESONANCE") and "match_value" in e.data:
                return float(e.data["match_value"])
        return None

    # -------------------------------------------------------------- geometry

    def category_box(self, weight: np.ndarray, n_dims: int, parameters: Any) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not getattr(parameters, "complement_coding", False) or len(weight) != 2 * n_dims:
            return None
        lower = np.asarray(weight[:n_dims], dtype=float)
        upper = 1.0 - np.asarray(weight[n_dims:], dtype=float)
        return lower, upper

    def input_vector(self, x: np.ndarray, parameters: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if getattr(parameters, "complement_coding", False):
            return np.concatenate([x, 1.0 - x])
        return x

    def input_labels(self, n_dims: int, parameters: Any) -> List[str]:
        labels = [f"x{i + 1}" for i in range(n_dims)]
        if getattr(parameters, "complement_coding", False):
            labels += [f"1−x{i + 1}" for i in range(n_dims)]
        return labels

    def describe_category(self, category, n_dims: int) -> str:
        text = f"C{category.id} · {category.n_points} point{'s' if category.n_points != 1 else ''}"
        if category.box is not None:
            lo, hi = category.box
            spans = [f"x{i + 1} {lo[i]:.2f}–{hi[i]:.2f}" for i in range(min(n_dims, 3))]
            text += " · box " + ", ".join(spans) + (" …" if n_dims > 3 else "")
        return text
