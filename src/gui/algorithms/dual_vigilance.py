"""Shared adapter logic for the dual vigilance variants (Fuzzy, Hypersphere, Gaussian).

`art.algorithms.dual_vigilance.DualVigilanceMixin` adds `lower_vigilance` /
`passed_lower` to VIGILANCE_TESTED and `cluster` / `parent` to
CATEGORY_CREATED. This mixin explains that extra data. Put it before the plain
variant's adapter (`class X(DualVigilanceAdapterMixin, HypersphereARTAdapter)`);
the wording uses that adapter's `region_noun` (box, circle, ellipse).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from art.execution.events import Event
from gui.algorithms.base import ParameterSpec, StoryLine
from gui.algorithms.search import fmt
from gui.models import cluster_name


def plural(noun: str) -> str:
    return noun + ("es" if noun.endswith(("x", "s")) else "s")


def with_article(noun: str) -> str:
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def vigilance_specs(rho: ParameterSpec, noun: str, upper: float, lower: float) -> Tuple[ParameterSpec, ParameterSpec]:
    """The upper and lower vigilance editors, derived from the plain variant's ρ editor."""
    return (
        replace(rho, label="Upper vigilance", symbol="ρ<sub>ub</sub>", default=upper,
                hint=f"How similar a point must be for {with_article(noun)} to learn it. Higher → more, smaller "
                     f"{plural(noun)}."),
        replace(rho, key="rho_lb", label="Lower vigilance", symbol="ρ<sub>lb</sub>", default=lower,
                hint=f"How similar a point must be to join the {noun}'s cluster as a new {noun}. Lower → fewer, "
                     "bigger clusters. Never above ρ_ub."),
    )


def explanation(name: str, citation: str, base: str, noun: str, note: str = "") -> str:
    """'In a nutshell' help text for a dual vigilance variant of `base`."""
    nouns = plural(noun)
    return f"""
<h3>{name} in a nutshell</h3>
<p>{name} ({citation}) is <b>{base} with two vigilance thresholds</b>. Categories are still
<b>{nouns}</b>, but every {noun} belongs to a <b>cluster</b> (A, B, C, …). A cluster can be made of many
{nouns}, so it can follow curved or stretched shapes that a single {noun} could never cover. {nouns.capitalize()}
and points are coloured by their cluster.</p>
<p>For every new point the network does the following:</p>
<ol>
<li><b>Compare</b> and <b>Pick best</b>: exactly as in {base}, the {noun} with the highest choice value T
becomes the candidate.</li>
<li><b>Match test</b> with two thresholds, the upper <b>ρ_ub</b> and the lower <b>ρ_lb</b>:
  <ul>
  <li>match ≥ ρ_ub: <b>resonance</b>. The candidate {noun} learns the point, as in {base}.</li>
  <li>ρ_lb ≤ match &lt; ρ_ub: the point is too far for the {noun} itself but close to its cluster. A
  <b>new {noun}</b> is created at the point and <b>joins the candidate's cluster</b>.</li>
  <li>match &lt; ρ_lb: the candidate is <b>rejected</b> and the next best {noun} is tried.</li>
  </ul></li>
<li>If every {noun} is rejected, a new {noun} is created that <b>starts a new cluster</b>.</li>
</ol>
<p>With ρ_lb = ρ_ub the algorithm is plain {base} (every {noun} is its own cluster).</p>
{note}
<p>Tip: click any point and use <i>Replay decision</i> to see step by step why it ended up in its cluster.</p>
"""


class DualVigilanceAdapterMixin:
    """Second vigilance and cluster wording on top of a SearchARTAdapter subclass."""

    region_noun: str

    def normalize_values(self, values: Mapping[str, Any]) -> Dict[str, Any]:
        result = super().normalize_values(values)
        if "rho" in result and "rho_lb" in result:
            result["rho_lb"] = min(float(result["rho_lb"]), float(result["rho"]))
        return result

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
