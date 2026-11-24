"""Plain-language summary of the selected point, shared by the point panel and the in-plot card."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from gui.models import ExecutionView
from gui.visualization.palette import category_hex

STATUS_COLORS = {
    "waiting": "#9a9a9a",
    "processing": "#ffd54a",
    "joined": "#3ddc84",
    "created": "#c98bdb",
}
_MUTED = "#8a8a8a"


@dataclass(frozen=True)
class PointSummary:
    index: int
    title_html: str            # "Point #12 (0.312, 0.799)"
    category_html: str         # coloured category (and cluster) name, or "none yet"
    match_text: str            # "0.823" or "–"
    status_key: str            # waiting | processing | joined | created
    status_text: str
    can_replay: bool           # the point has been presented at least once in the recorded history
    decision_label: str        # "Show decision" or "Run until decided"
    decision_tooltip: str
    can_decide: bool

    @property
    def status_html(self) -> str:
        return f"<span style='color:{STATUS_COLORS[self.status_key]}'>{self.status_text}</span>"


def summarize_point(view: ExecutionView, max_coordinates: int = 6) -> Optional[PointSummary]:
    """Summary of `view.selected_sample` at the current position, or None when nothing is selected."""
    index = view.selected_sample
    ds = view.dataset
    if index is None or index >= ds.n_samples:
        return None

    coords = ", ".join(f"{v:.3f}" for v in ds.data[index][:max_coordinates])
    more = ", …" if ds.n_dims > max_coordinates else ""
    title = f"Point #{index + 1}  <span style='color:{_MUTED}'>({coords}{more})</span>"

    record = view.selected_record
    events = view.selected_events
    category = view.assignments.get(index)

    if category is not None:
        color = category_hex(view.color_index(category))
        category_html = f"<b style='color:{color}'>{view.category_name(category)}</b>"
    else:
        category_html = f"<span style='color:{_MUTED}'>none yet</span>"

    match = view.algorithm.match_value(events) if events else None
    match_text = f"{match:.3f}" if match is not None else "–"

    if category is not None:
        created = any(e.type_name == "CATEGORY_CREATED" for e in events)
        key = "created" if created else "joined"
        verb = "Created new category" if created else "Joined category"
        text = f"{verb} {view.category_name(category)} at step {record.end_step}"
    elif events:
        key, text = "processing", "Being processed right now"
    elif record is not None and record.end_step is not None:
        key, text = "waiting", f"Not presented yet at this step (decided at step {record.end_step})"
    else:
        key, text = "waiting", "Waiting to be presented"

    if record is not None and record.end_step is not None:
        label = "Show decision"
        tooltip = f"Jump to step {record.end_step}, where its category was decided"
        can_decide = record.end_step != view.position
    else:
        label = "Run until decided"
        tooltip = "Run the simulation until this point gets a category"
        can_decide = True

    return PointSummary(
        index=index,
        title_html=title,
        category_html=category_html,
        match_text=match_text,
        status_key=key,
        status_text=text,
        can_replay=record is not None,
        decision_label=label,
        decision_tooltip=tooltip,
        can_decide=can_decide,
    )
