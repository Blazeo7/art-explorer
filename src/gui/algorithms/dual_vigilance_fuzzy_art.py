from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Mapping, Sequence

from art.algorithms.dual_vigilance_fuzzy_art import DualVigilanceFuzzyART, DualVigilanceFuzzyARTParameters
from art.execution.events import Event
from gui.algorithms.base import StoryLine
from gui.algorithms.fuzzy_art import FuzzyARTAdapter
from gui.algorithms.search import fmt
from gui.models import cluster_name

_FUZZY = {spec.key: spec for spec in FuzzyARTAdapter.parameters}


class DualVigilanceFuzzyARTAdapter(FuzzyARTAdapter):
    """Fuzzy ART adapter plus the second vigilance and cluster wording."""

    key = "dual_vigilance_fuzzy_art"
    name = "Dual Vigilance Fuzzy ART"
    algorithm_class = DualVigilanceFuzzyART
    parameters_class = DualVigilanceFuzzyARTParameters
    summary = ("Fuzzy ART with two vigilances. Small boxes are chained into clusters (A, B, …), so a cluster "
               "can take any shape.")
    parameters = (
        replace(_FUZZY["rho"], label="Upper vigilance", symbol="ρ<sub>ub</sub>", default=0.9,
                hint="How similar a point must be for a box to learn it. Higher → more, smaller boxes."),
        replace(_FUZZY["rho"], key="rho_lb", label="Lower vigilance", symbol="ρ<sub>lb</sub>", default=0.8,
                hint="How similar a point must be to join the box's cluster as a new box. Lower → fewer, "
                     "bigger clusters. Never above ρ_ub."),
        _FUZZY["beta"],
        _FUZZY["alpha"],
        _FUZZY["complement_coding"],
        _FUZZY["sigmoid_center"],
        _FUZZY["sigmoid_scale"],
    )
    explanation_html = """
<h3>Dual Vigilance Fuzzy ART in a nutshell</h3>
<p>Dual Vigilance Fuzzy ART (Brito da Silva, Elnabarawy &amp; Wunsch, 2019) is <b>Fuzzy ART with two
vigilance thresholds</b>. Categories are still <b>boxes</b>, but every box belongs to a <b>cluster</b>
(A, B, C, …). A cluster can be made of many boxes, so it can follow curved or stretched shapes that a
single box could never cover. Boxes and points are coloured by their cluster.</p>
<p>For every new point the network does the following:</p>
<ol>
<li><b>Compare</b> and <b>Pick best</b>: exactly as in Fuzzy ART, the box with the highest choice value T
becomes the candidate.</li>
<li><b>Match test</b> with two thresholds, the upper <b>ρ_ub</b> and the lower <b>ρ_lb</b>:
  <ul>
  <li>match ≥ ρ_ub: <b>resonance</b>. The candidate box learns the point and grows, as in Fuzzy ART.</li>
  <li>ρ_lb ≤ match &lt; ρ_ub: the point is too far for the box itself but close to its cluster. A
  <b>new box</b> is created at the point and <b>joins the candidate's cluster</b>.</li>
  <li>match &lt; ρ_lb: the candidate is <b>rejected</b> and the next best box is tried.</li>
  </ul></li>
<li>If every box is rejected, a new box is created that <b>starts a new cluster</b>.</li>
</ol>
<p>With ρ_lb = ρ_ub the algorithm is plain Fuzzy ART (every box is its own cluster).</p>
<p>Tip: click any point and use <i>Replay decision</i> to see step by step why it ended up in its cluster.</p>
"""

    def normalize_values(self, values: Mapping[str, Any]) -> Dict[str, Any]:
        result = dict(values)
        if "rho" in result and "rho_lb" in result:
            result["rho_lb"] = min(float(result["rho_lb"]), float(result["rho"]))
        return result

    # ---------------------------------------------------------- event meaning

    def describe_event(self, event: Event) -> str:
        t, c, d = event.type_name, event.category_id, event.data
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
                    return f"New box C{c} is created at the point and joins cluster {cluster} (next to C{d['parent']})"
                if c == 0:
                    return f"First point, so new box C0 starts cluster {cluster}"
                return f"No cluster fits, so new box C{c} starts a new cluster {cluster}"
        except (KeyError, TypeError, ValueError):
            pass
        return super().describe_event(event)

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
                    text = f"New box C{c} added to cluster {cluster}"
                elif c == 0:
                    text = f"First point, so C{c} starts cluster {cluster}"
                else:
                    text = f"Nothing fitted, so C{c} starts new cluster {cluster}"
                lines.append(StoryLine(text, "resonant", e.step))
            else:
                lines.extend(super().decision_story([e]))
        return lines

    def match_value(self, events: Sequence[Event]) -> float | None:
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
