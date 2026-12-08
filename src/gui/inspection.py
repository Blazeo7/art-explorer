"""Plain-language summaries of the inspected point or category, shown by the in-plot InspectorCard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from gui.models import ExecutionView, class_name, cluster_name
from gui.visualization.palette import category_hex, theme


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
    can_decide_now: bool = False  # waiting: can be presented ahead of the others
    class_rows: Tuple[Tuple[str, str], ...] = ()  # supervised: (caption, html) of the true and predicted class

    @property
    def status_html(self) -> str:
        return f"<span style='color:{theme().point_status[self.status_key]}'>{self.status_text}</span>"


def summarize_point(view: ExecutionView, max_coordinates: int = 6) -> Optional[PointSummary]:
    """Summary of `view.selected_sample` at the current position, or None when nothing is selected."""
    index = view.selected_sample
    ds = view.dataset
    if index is None or index >= ds.n_samples:
        return None

    coords = ", ".join(f"{v:.3f}" for v in ds.data[index][:max_coordinates])
    more = ", …" if ds.n_dims > max_coordinates else ""
    title = f"Point #{index + 1}  <span style='color:{theme().muted}'>({coords}{more})</span>"

    record = view.selected_record
    events = view.selected_events
    category = view.assignments.get(index)

    if category is not None:
        color = category_hex(view.color_index(category))
        category_html = f"<b style='color:{color}'>{view.category_name(category)}</b>"
    else:
        category_html = f"<span style='color:{theme().muted}'>none yet</span>"

    match = view.algorithm.match_value(events) if events else None
    match_text = f"{match:.3f}" if match is not None else "–"

    predicted = next((e for e in events if e.type_name == "CLASS_PREDICTED"), None)
    if category is not None and predicted is not None:
        key = "joined"
        text = (f"Test point: classified as {class_name(view.class_of.get(category))} by "
                f"{view.category_name(category)} at step {record.end_step}, not learned")
    elif category is not None:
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
        tooltip = "Run the simulation in order until this point gets a category"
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
        can_decide_now=record is None,
        class_rows=_class_rows(view, index, category) if view.supervised else (),
    )


def _class_html(label) -> str:
    if label is None:
        return f"<span style='color:{theme().muted}'>?</span>"
    return f"<b style='color:{category_hex(label)}'>● {class_name(label)}</b>"


def _class_rows(view: ExecutionView, index: int, category: Optional[int]) -> Tuple[Tuple[str, str], ...]:
    """The point's class and, once decided, the class its category stands for (with ✓ / ✗)."""
    true = view.sample_label(index)
    rows = [("Class", _class_html(true) if true is not None
             else f"<span style='color:{theme().muted}'>none (test point)</span>")]
    predicted = view.class_of.get(category) if category is not None else None
    if predicted is not None and true is None:
        rows.append(("Predicted", _class_html(predicted)))
    elif predicted is not None and predicted != true:
        rows.append(("Predicted", _class_html(predicted)
                     + f" <span style='color:{theme().states['rejected']}'>✗</span>"))
    return tuple(rows)


@dataclass(frozen=True)
class CategorySummary:
    category_id: int
    title_html: str                      # coloured "Category C3" (and cluster)
    rows: Tuple[Tuple[str, str], ...]    # (caption, value) pairs, algorithm specific
    created_step: Optional[int]          # step that created the category, if recorded
    can_show_creation: bool


def summarize_category(view: ExecutionView) -> Optional[CategorySummary]:
    """Summary of `view.selected_category` at the current position, or None when nothing is selected."""
    cid = view.selected_category
    category = next((c for c in view.categories if c.id == cid), None)
    if category is None:
        return None
    color = category_hex(view.color_index(cid))
    title = f"<span style='color:{color}'>■</span> Category <b style='color:{color}'>C{cid}</b>"

    rows = [("Points", str(category.n_points))]
    if category.cluster is not None:
        rows.append(("Cluster", f"<b style='color:{color}'>{cluster_name(category.cluster)}</b>"))
    if category.label is not None:
        rows.append(("Class", _class_html(category.label)))
    rows.extend(view.algorithm.category_details(category, view.dataset.n_dims))

    created = next(
        (e.step for e in view.events if e.type_name == "CATEGORY_CREATED" and e.category_id == cid), None
    )
    return CategorySummary(
        category_id=cid,
        title_html=title,
        rows=tuple(rows),
        created_step=created,
        can_show_creation=created is not None and created != view.position,
    )
