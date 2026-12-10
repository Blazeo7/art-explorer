"""The modes a family can run in besides plain ART, as adapter mixins.

Each mixin goes before the family's adapter (`type(name, (Mixin, FuzzyARTAdapter), ...)`,
see catalog.py) and words its events with the family's `region_noun` (box,
circle, ellipse).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from art.execution.events import Event
from gui.algorithms.base import PhaseSpec, StoryLine
from gui.algorithms.search import SEARCH_PHASES, fmt
from gui.models import CategoryShape, class_name, cluster_name


class DualVigilanceAdapterMixin:
    """Second vigilance and cluster wording on top of a family's adapter.

    `art.algorithms.DualVigilanceMixin` adds `lower_vigilance` / `passed_lower`
    to VIGILANCE_TESTED and `cluster` / `parent` to CATEGORY_CREATED; this
    explains that extra data in the family's words (`region_noun`).
    """

    def normalize_values(self, values: Mapping[str, Any]) -> Dict[str, Any]:
        result = super().normalize_values(values)
        if "rho" in result and "rho_lb" in result:
            result["rho_lb"] = min(float(result["rho_lb"]), float(result["rho"]))
        return result

    def reach_shape(self, weight: np.ndarray, n_dims: int, parameters: Any) -> Optional[CategoryShape]:
        if parameters is None:
            return None
        return self.match_region(weight, n_dims, parameters, parameters.rho_lb)

    # ---------------------------------------------------------- event meaning

    def describe_event(self, event: Event) -> str:
        t, c, d, noun = event.type_name, event.category_id, event.data, self.region_noun
        try:
            if t == "VIGILANCE_TESTED" and "passed_lower" in d:
                m, ub, lb = fmt(d["match_value"]), fmt(d["vigilance"]), fmt(d["lower_vigilance"])
                if d["passed"]:
                    return f"Match test: {m} ≥ ρ_ub {ub}, so C{c} is similar enough to learn the point"
                if d["passed_lower"]:
                    return (f"Match test: ρ_lb {lb} ≤ {m} < ρ_ub {ub}, so the point is too far for C{c} itself "
                            f"but close to its cluster")
                return f"Match test: {m} < ρ_lb {lb}, so C{c} is too far even for its cluster"
            if t == "CATEGORY_CREATED" and "cluster" in d:
                cluster = cluster_name(int(d["cluster"]))
                if "parent" in d:
                    return (f"New {noun} C{c} is created at the point and joins cluster {cluster} "
                            f"(next to C{d['parent']})")
                if c == 0:
                    return f"First point, so new {noun} C0 starts cluster {cluster}"
                return f"No cluster fits, so new {noun} C{c} starts a new cluster {cluster}"
        except (KeyError, TypeError, ValueError):
            pass
        return super().describe_event(event)

    def event_details(self, event: Event) -> str:
        text = super().event_details(event)
        d = event.data
        if event.type_name == "VIGILANCE_TESTED" and "lower_vigilance" in d:
            text = text.replace("vigilance ρ =", "upper vigilance ρ_ub =")
            text += f"\nlower vigilance ρ_lb = {fmt(d['lower_vigilance'])}"
        return text

    def category_notes(self, events: Sequence[Event]) -> Dict[int, str]:
        notes = super().category_notes(events)
        for e in events:
            if e.type_name == "VIGILANCE_TESTED" and e.category_id is not None and "passed_lower" in e.data:
                m = float(e.data["match_value"])
                if e.data["passed"]:
                    notes[e.category_id] = f"M {m:.2f} ≥ ρub"
                elif e.data["passed_lower"]:
                    notes[e.category_id] = f"M {m:.2f} ≥ ρlb"
                else:
                    notes[e.category_id] = f"M {m:.2f} < ρlb"
        return notes

    def decision_story(self, events: Sequence[Event]) -> List[StoryLine]:
        lines: List[StoryLine] = []
        for e in events:
            t, c, d = e.type_name, e.category_id, e.data
            if t == "VIGILANCE_TESTED" and "passed_lower" in d:
                m = fmt(d["match_value"])
                if d["passed"]:
                    lines.append(StoryLine(f"Tried C{c}: match {m} ≥ ρ_ub {fmt(d['vigilance'])}, accepted",
                                           "resonant", e.step))
                elif d["passed_lower"]:
                    lines.append(StoryLine(f"Tried C{c}: match {m} ≥ ρ_lb {fmt(d['lower_vigilance'])} only, "
                                           f"close to its cluster", "active", e.step))
                else:
                    lines.append(StoryLine(f"Tried C{c}: match {m} < ρ_lb {fmt(d['lower_vigilance'])}, rejected",
                                           "rejected", e.step))
            elif t == "CATEGORY_CREATED" and "cluster" in d:
                cluster = cluster_name(int(d["cluster"]))
                if "parent" in d:
                    text = f"New {self.region_noun} C{c} added to cluster {cluster}"
                elif c == 0:
                    text = f"First point, so C{c} starts cluster {cluster}"
                else:
                    text = f"Nothing fitted, so C{c} starts new cluster {cluster}"
                lines.append(StoryLine(text, "resonant", e.step))
            else:
                lines.extend(super().decision_story([e]))
        return lines

    def match_value(self, events: Sequence[Event]) -> Optional[float]:
        for e in reversed(events):
            if e.type_name in ("VIGILANCE_TESTED", "RESONANCE") and "match_value" in e.data:
                return float(e.data["match_value"])
            if e.type_name == "CATEGORY_CREATED" and "match_value" in e.data:
                return float(e.data["match_value"])
        return super().match_value(events)

    def describe_category(self, category, n_dims: int) -> str:
        text = super().describe_category(category, n_dims)
        if category.cluster is not None:
            text = text.replace(f"C{category.id} ·", f"C{category.id} · cluster {cluster_name(category.cluster)} ·", 1)
        return text


_SEARCH = {spec.key: spec for spec in SEARCH_PHASES}

ARTMAP_PHASES = (
    _SEARCH["CHOICE"],
    _SEARCH["SELECTION"],
    PhaseSpec("VIGILANCE", "Match test",
              "Is the point similar enough to the candidate? Match ≥ ρ, which starts at ρ̄ for every point."),
    PhaseSpec("LABEL_CHECK", "Class check", "Does the candidate belong to the point's class?"),
    PhaseSpec("REJECTION", "Reject",
              "The candidate failed the match test or has the wrong class. A wrong class raises ρ just above "
              "its match (match tracking). Search continues.", "rejected"),
    _SEARCH["RESONANCE"],
    PhaseSpec("LEARNING", "Learn",
              "The winning category adapts its weights, or a new category is created for the point's class.",
              "resonant"),
)

_ARTMAP_PHASE_OF = {"LABEL_CHECKED": "LABEL_CHECK", "MATCH_TRACKING": "REJECTION", "CLASS_PREDICTED": "SELECTION"}


class ARTMAPAdapterMixin:
    """Class check, match tracking and class wording on top of a family's adapter.

    `art.algorithms.ARTMAPMixin` adds LABEL_CHECKED, MATCH_TRACKING and
    CLASS_PREDICTED and puts `label` on CATEGORY_CREATED.
    """

    supervised = True
    phases = ARTMAP_PHASES

    def assignment(self, event: Event) -> Optional[int]:
        if event.type_name == "CLASS_PREDICTED":
            return event.category_id
        return super().assignment(event)

    def event_phase(self, event: Event) -> Optional[str]:
        return _ARTMAP_PHASE_OF.get(event.type_name) or super().event_phase(event)

    def event_tone(self, event: Event) -> str:
        if event.type_name == "LABEL_CHECKED":
            return "active" if event.data.get("passed") else "rejected"
        if event.type_name == "CLASS_PREDICTED":
            return "resonant"
        return super().event_tone(event)

    # ---------------------------------------------------------- event meaning

    def describe_event(self, event: Event) -> str:
        t, c, d, noun = event.type_name, event.category_id, event.data, self.region_noun
        try:
            if t == "LABEL_CHECKED":
                mine, theirs = class_name(d["label"]), class_name(d["predicted_label"])
                if d["passed"]:
                    return f"Class check: C{c} is {theirs}, the same as the point, so it may learn it"
                return f"Class check: C{c} is {theirs}, but the point is {mine}. Wrong class!"
            if t == "MATCH_TRACKING":
                left = len(d.get("remaining_candidates", []))
                rest = f"{left} candidate{'s' if left != 1 else ''} left" if left else "no candidates left"
                return (f"Match tracking: ρ rises from {fmt(d['old_vigilance'])} to {fmt(d['vigilance'])}, just above "
                        f"C{c}'s match, and C{c} is rejected ({rest})")
            if t == "CLASS_PREDICTED":
                if c is None:
                    return "Test point, but there are no categories yet, so it gets no class"
                return (f"Test point: C{c} fits best (T = {fmt(d['choice_value'])}), so the prediction is "
                        f"{class_name(d['predicted_label'])}. Nothing is learned")
            if t == "CATEGORY_CREATED" and d.get("label") is not None:
                label = class_name(d["label"])
                if c == 0:
                    return f"First point, so new {noun} C0 is created for {label}"
                return f"No {noun} fits, so new {noun} C{c} is created for {label}"
        except (KeyError, TypeError, ValueError):
            pass
        return super().describe_event(event)

    def event_details(self, event: Event) -> str:
        t, c, d = event.type_name, event.category_id, event.data
        try:
            if t == "LABEL_CHECKED":
                return (f"map field: C{c} → {class_name(d['predicted_label'])}\n"
                        f"point: {class_name(d['label'])}")
            if t == "MATCH_TRACKING":
                return (f"ρ = match + ε = {fmt(d['match_value'])} + {d['epsilon']} = {fmt(d['vigilance'])}\n"
                        f"(was {fmt(d['old_vigilance'])}; back to ρ̄ for the next point)")
            if t == "CLASS_PREDICTED" and c is not None:
                return (f"highest choice: C{c}, T = {fmt(d['choice_value'])}\n"
                        f"match = {fmt(d['match_value'])}\nprediction: {class_name(d['predicted_label'])}")
        except (KeyError, TypeError, ValueError):
            pass
        return super().event_details(event)

    def category_states(self, events: Sequence[Event]) -> Dict[int, str]:
        states = super().category_states(events)
        for e in events:
            if e.category_id is None:
                continue
            if e.type_name == "LABEL_CHECKED":
                states[e.category_id] = "active"
            elif e.type_name == "MATCH_TRACKING":
                states[e.category_id] = "rejected"
            elif e.type_name == "CLASS_PREDICTED":
                states[e.category_id] = "resonant"
        return states

    def category_notes(self, events: Sequence[Event]) -> Dict[int, str]:
        notes = super().category_notes(events)
        for e in events:
            if e.category_id is None:
                continue
            if e.type_name == "LABEL_CHECKED":
                notes[e.category_id] = "class ✓" if e.data.get("passed") else "class ✗"
            elif e.type_name == "MATCH_TRACKING":
                notes[e.category_id] = f"ρ → {float(e.data['vigilance']):.2f}"
            elif e.type_name == "CLASS_PREDICTED":
                notes[e.category_id] = "predicts"
        return notes

    def decision_story(self, events: Sequence[Event]) -> List[StoryLine]:
        lines: List[StoryLine] = []
        for e in events:
            t, c, d = e.type_name, e.category_id, e.data
            if t == "LABEL_CHECKED":
                if d.get("passed"):
                    lines.append(StoryLine(f"C{c} has the right class", "resonant", e.step))
                else:
                    lines.append(StoryLine(f"C{c} is {class_name(d.get('predicted_label'))}, the wrong class",
                                           "rejected", e.step))
            elif t == "MATCH_TRACKING":
                lines.append(StoryLine(f"Match tracking raised ρ to {fmt(d['vigilance'])}", "rejected", e.step))
            elif t == "CLASS_PREDICTED":
                text = ("No categories to predict from" if c is None
                        else f"Predicted {class_name(d.get('predicted_label'))} (C{c} fits best)")
                lines.append(StoryLine(text, "resonant", e.step))
            elif t == "CATEGORY_CREATED" and d.get("label") is not None:
                reason = "First point" if c == 0 else "Nothing fitted"
                lines.append(StoryLine(f"{reason}, so new C{c} was created for {class_name(d['label'])}",
                                       "resonant", e.step))
            else:
                lines.extend(super().decision_story([e]))
        return lines

    def match_value(self, events: Sequence[Event]) -> Optional[float]:
        for e in reversed(events):
            if e.type_name == "CLASS_PREDICTED":
                value = e.data.get("match_value")
                return None if value is None else float(value)
            if e.type_name in ("WEIGHTS_UPDATED", "CATEGORY_CREATED", "RESONANCE"):
                break
        return super().match_value(events)

    def describe_category(self, category, n_dims: int) -> str:
        text = super().describe_category(category, n_dims)
        if category.label is not None:
            text = text.replace(f"C{category.id} ·", f"C{category.id} · {class_name(category.label)} ·", 1)
        return text
