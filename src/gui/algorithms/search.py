"""Shared adapter for ART variants built on the classic search cycle.

Every `art.algorithms.search_art.SearchART` variant emits the same event types
(CHOICE_CALCULATED → CATEGORY_SELECTED → VIGILANCE_TESTED →
CATEGORY_REJECTED … | RESONANCE → WEIGHTS_UPDATED, or CATEGORY_CREATED), so
they share the plain-language explanations defined here. Subclasses set
`region_noun` ("box", "circle", ...) and provide creation, parameters,
geometry and the formula tooltips.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from art.execution.events import Event
from gui.algorithms.base import AlgorithmAdapter, PhaseSpec, StoryLine

_PHASE_OF = {
    "CHOICE_CALCULATED": "CHOICE",
    "CATEGORY_SELECTED": "SELECTION",
    "VIGILANCE_TESTED": "VIGILANCE",
    "CATEGORY_REJECTED": "REJECTION",
    "RESONANCE": "RESONANCE",
    "WEIGHTS_UPDATED": "LEARNING",
    "CATEGORY_CREATED": "LEARNING",
}

SEARCH_PHASES = (
    PhaseSpec("CHOICE", "Compare", "Every category computes how well it fits the point (choice value T)."),
    PhaseSpec("SELECTION", "Pick best", "The category with the highest T becomes the candidate."),
    PhaseSpec("VIGILANCE", "Match test", "Is the point similar enough to the candidate? It must reach match ≥ ρ."),
    PhaseSpec("REJECTION", "Reject",
              "The candidate failed the match test. Search continues with the next best.", "rejected"),
    PhaseSpec("RESONANCE", "Resonate", "The candidate passed. Network and point 'resonate'.", "resonant"),
    PhaseSpec("LEARNING", "Learn",
              "The winning category adapts its weights (or a new category is created).", "resonant"),
)


def fmt(value: float) -> str:
    return f"{float(value):.3f}"


def fmt_vector(values, limit: int = 8) -> str:
    values = list(values)
    shown = ", ".join(f"{float(v):.3f}" for v in values[:limit])
    return f"[{shown}{', …' if len(values) > limit else ''}]"


class SearchARTAdapter(AlgorithmAdapter):
    """Event semantics common to every ART variant using choice / vigilance / reset search."""

    region_noun = "region"
    phases = SEARCH_PHASES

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
                text = ", ".join(f"C{k} {fmt(v)}" for k, v in ranked[:4])
                more = f" … (+{len(ranked) - 4})" if len(ranked) > 4 else ""
                noun = "category" if len(ranked) == 1 else "categories"
                return f"Compared with {len(ranked)} {noun}. Choice T: {text}{more}"
            if t == "CATEGORY_SELECTED":
                return f"C{c} is the best remaining candidate (T = {fmt(d['choice_value'])})"
            if t == "VIGILANCE_TESTED":
                if d["passed"]:
                    return f"Match test: {fmt(d['match_value'])} ≥ ρ {fmt(d['vigilance'])}, so C{c} is similar enough"
                return f"Match test: {fmt(d['match_value'])} < ρ {fmt(d['vigilance'])}, so C{c} is not similar enough"
            if t == "CATEGORY_REJECTED":
                left = len(d.get("remaining_candidates", []))
                rest = f"{left} candidate{'s' if left != 1 else ''} left" if left else "no candidates left"
                return f"C{c} rejected for this point ({rest})"
            if t == "RESONANCE":
                return f"Resonance: C{c} accepts the point"
            if t == "WEIGHTS_UPDATED":
                return self.describe_learning(event)
            if t == "CATEGORY_CREATED":
                if c == 0:
                    return "First point, so new category C0 is created around it"
                return f"No category fits, so new category C{c} is created around the point"
        except (KeyError, TypeError, ValueError):
            pass
        return super().event_details(event).replace("\n", ", ")

    def describe_learning(self, event: Event) -> str:
        """Plain-language text for WEIGHTS_UPDATED; override when the default wording does not fit."""
        c, d = event.category_id, event.data
        if float(d.get("beta", 1.0)) >= 1.0:
            return f"C{c} learns: its {self.region_noun} grows to include the point"
        return f"C{c} learns: its {self.region_noun} moves toward the point (β = {d['beta']})"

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
                    f"Tried C{c}: match {fmt(d['match_value'])} {mark} ρ {fmt(d['vigilance'])}, {verdict}",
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
