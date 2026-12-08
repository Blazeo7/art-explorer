from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPen
from PyQt6.QtWidgets import QGraphicsEllipseItem, QGraphicsScene, QGraphicsView

from gui.models import ExecutionView
from gui.visualization.palette import category_color, qcolor, theme


def _visible(n: int, cap: int) -> Tuple[List[int], Optional[int]]:
    if n <= cap:
        return list(range(n)), None
    head = cap // 2
    tail = cap - head
    return list(range(head)) + list(range(n - tail, n)), head


class _CategoryNode(QGraphicsEllipseItem):
    def __init__(self, x: float, y: float, r: float, category_id: int, on_click) -> None:
        super().__init__(x - r, y - r, 2 * r, 2 * r)
        self._category_id = category_id
        self._on_click = on_click
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event) -> None:
        self._on_click(self._category_id)
        event.accept()


def _map_link(view: ExecutionView) -> Tuple[Optional[int], Optional[str]]:
    """The category whose class is being checked for the current input, and how it went (a state tone)."""
    link: Tuple[Optional[int], Optional[str]] = (None, None)
    for e in view.current_events:
        t = e.type_name
        if t == "CATEGORY_SELECTED":
            link = (None, None)
        elif t == "LABEL_CHECKED":
            link = (e.category_id, "resonant" if e.data.get("passed") else "rejected")
        elif t == "MATCH_TRACKING":
            link = (e.category_id, "rejected")
        elif t in ("CLASS_PREDICTED", "CATEGORY_CREATED") and e.category_id is not None:
            link = (e.category_id, "resonant")
    return link


def _tracked_vigilance(view: ExecutionView) -> Optional[float]:
    """ρ raised by match tracking for the current input, if it was."""
    raised = [e.data["vigilance"] for e in view.current_events if e.type_name == "MATCH_TRACKING"]
    return float(raised[-1]) if raised else None


class NetworkView(QGraphicsView):
    """Input layer (F1) and category layer (F2) with their weighted connections, plus the map
    field (one node per class) for supervised algorithms.

    Clicking a category node selects it (clicking it again deselects it); with a
    category selected only its connections are drawn.
    """

    category_clicked = pyqtSignal(object)  # category id or None

    MAX_F1 = 16
    MAX_F2 = 16
    X1, X2, X3 = 110.0, 330.0, 590.0
    MAP_START = 110.0  # map field links start this far right of F2, after the category labels and notes
    RADIUS, DY, TOP = 9.0, 30.0, 46.0

    def __init__(self, parent=None) -> None:
        self._scene = QGraphicsScene()
        super().__init__(self._scene, parent)
        self._view: Optional[ExecutionView] = None
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QBrush(QColor(theme().plot_bg)))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

    def update_view(self, view: ExecutionView) -> None:
        self._view = view
        self._rebuild()

    def apply_theme(self) -> None:
        self.setBackgroundBrush(QBrush(QColor(theme().plot_bg)))
        self._rebuild()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def mousePressEvent(self, event) -> None:
        if self.itemAt(event.pos()) is None or not isinstance(self.itemAt(event.pos()), _CategoryNode):
            if self._view is not None and self._view.selected_category is not None:
                self._emit_later(None)
        super().mousePressEvent(event)

    def _fit(self) -> None:
        rect = self._scene.sceneRect()
        if not rect.isEmpty():
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def _emit_later(self, category_id: Optional[int]) -> None:
        # The scene is rebuilt in response; defer so the clicked item is not deleted mid-event.
        QTimer.singleShot(0, lambda: self.category_clicked.emit(category_id))

    def _on_node(self, category_id: int) -> None:
        selected = self._view.selected_category if self._view is not None else None
        self._emit_later(None if selected == category_id else category_id)

    def _label(self, text: str, x: float, y: float, align_right: bool = False, bold: bool = False,
               color: Optional[QColor] = None, size: int = 9) -> None:
        item = self._scene.addSimpleText(text)
        item.setBrush(QBrush(color if color is not None else QColor(theme().net_text)))
        font = item.font()
        font.setPointSize(size)
        font.setBold(bold)
        item.setFont(font)
        width = item.boundingRect().width()
        item.setPos(x - width if align_right else x, y - item.boundingRect().height() / 2)

    def _rebuild(self) -> None:
        scene = self._scene
        scene.clear()
        view = self._view
        t = theme()
        n_in = len(view.input_labels) if view is not None else 0
        if view is None or n_in == 0:
            self._label("No input", 20, 20, color=QColor(t.muted))
            scene.setSceneRect(scene.itemsBoundingRect().adjusted(-20, -20, 20, 20))
            self._fit()
            return

        X1, X2, R, DY, TOP = self.X1, self.X2, self.RADIUS, self.DY, self.TOP
        cats = list(view.categories)
        f1_idx, f1_gap = _visible(n_in, self.MAX_F1)
        f2_idx, f2_gap = _visible(len(cats), self.MAX_F2)
        f1_slots = len(f1_idx) + (1 if f1_gap is not None else 0)
        f2_slots = len(f2_idx) + (1 if f2_gap is not None else 0) + 1
        classes = sorted(set(view.dataset.classes) | set(view.class_of.values())) if view.supervised else []
        height = max(f1_slots, f2_slots, len(classes), 3) * DY

        def slot(pos: int, gap: Optional[int]) -> int:
            return pos + (1 if gap is not None and pos >= gap else 0)

        def y_of(slots: int, s: int) -> float:
            return TOP + (height - slots * DY) / 2 + s * DY + DY / 2

        f1_y = {i: y_of(f1_slots, slot(p, f1_gap)) for p, i in enumerate(f1_idx)}
        f2_y = {j: y_of(f2_slots, slot(p, f2_gap)) for p, j in enumerate(f2_idx)}
        unc_y = y_of(f2_slots, f2_slots - 1)

        self._label("Input layer F1", X1, 16, bold=True, align_right=False)
        self._label("Categories F2", X2 - 40, 16, bold=True)
        if view.supervised:
            self._draw_map_field(view, classes, f2_idx, f2_y, lambda c: y_of(len(classes), c))

        selected = view.selected_category
        for j in f2_idx:
            cat = cats[j]
            if selected is not None and cat.id != selected:
                continue
            state = view.category_states.get(cat.id)
            if state and selected is None:
                base = QColor(t.states[state])
            else:
                base = category_color(view.color_index(cat.id))
            emphasis = selected is not None or state is not None
            for i in f1_idx:
                w = float(np.clip(cat.weight[i], 0.0, 1.0)) if i < len(cat.weight) else 0.0
                c = QColor(base)
                c.setAlpha(int((60 if emphasis else 18) + (195 if emphasis else 90) * w))
                scene.addLine(X1 + R, f1_y[i], X2 - R, f2_y[j], QPen(c, 0.6 + (2.4 if emphasis else 1.2) * w))
        if selected is None:
            faint = QPen(qcolor(t.faint_edge), 0.6, Qt.PenStyle.DotLine)
            for i in f1_idx:
                scene.addLine(X1 + R, f1_y[i], X2 - R, unc_y, faint)

        vec = view.input_vector if view.input_vector is not None and len(view.input_vector) == n_in else None
        brightness = None
        if vec is not None:
            # Inputs are usually in [0, 1]; raw unbounded coordinates are rescaled so alpha stays in 0..255.
            lo, hi = float(np.min(vec)), float(np.max(vec))
            if lo >= 0.0 and hi <= 1.0:
                brightness = vec
            else:
                brightness = (vec - lo) / (hi - lo) if hi > lo else np.full(n_in, 0.5)
        for i in f1_idx:
            fill = QColor(t.f1_fill)
            fill.setAlpha(int(40 + 215 * brightness[i]) if brightness is not None else 70)
            node = scene.addEllipse(X1 - R, f1_y[i] - R, 2 * R, 2 * R, QPen(QColor(t.f1_pen), 1.2), QBrush(fill))
            value = f" = {vec[i]:.2f}" if vec is not None else ""
            node.setToolTip(f"Input node {view.input_labels[i]}{value}\nBrighter = larger value")
            self._label(f"{view.input_labels[i]}{value}", X1 - R - 6, f1_y[i], align_right=True)
        if f1_gap is not None:
            self._label("⋮", X1 - 3, y_of(f1_slots, f1_gap))

        for j in f2_idx:
            cat = cats[j]
            state = view.category_states.get(cat.id)
            if cat.id == selected:
                pen = QPen(QColor(t.selection), 3)
            elif state in t.states:
                pen = QPen(QColor(t.states[state]), 3)
            else:
                pen = QPen(QColor(t.f2_pen), 1.2)
            node = _CategoryNode(X2, f2_y[j], R + 2, cat.id, self._on_node)
            node.setPen(pen)
            fill = category_color(view.color_index(cat.id))
            if selected is not None and cat.id != selected:
                fill.setAlpha(90)
            node.setBrush(QBrush(fill))
            node.setToolTip(
                f"Category {view.category_name(cat.id)}: {cat.n_points} points\nClick to show only its connections"
            )
            scene.addItem(node)
            self._label(f"C{cat.id}", X2 + R + 7, f2_y[j], bold=cat.id == selected)
            note = view.category_notes.get(cat.id)
            if note:
                color = QColor(t.states[state]) if state in t.states else QColor(t.muted)
                self._label(note, X2 + R + 34, f2_y[j], color=color, size=8)
        if f2_gap is not None:
            self._label("⋮", X2 - 3, y_of(f2_slots, f2_gap))

        unc = scene.addEllipse(X2 - R - 2, unc_y - R - 2, 2 * (R + 2), 2 * (R + 2),
                               QPen(QColor(t.uncommitted), 1.5, Qt.PenStyle.DashLine), QBrush(Qt.BrushStyle.NoBrush))
        unc.setToolTip("Uncommitted node: becomes a new category when no existing one fits")

        width = self.X3 + 80 if view.supervised else X2 + 130
        scene.setSceneRect(QRectF(0, 0, width, TOP + height + 12))
        self._fit()

    def _draw_map_field(self, view: ExecutionView, classes: List[int], f2_idx: List[int], f2_y, class_y) -> None:
        """Class nodes, each category's link to its class and the class check of the current input."""
        scene, t, R, X2, X3 = self._scene, theme(), self.RADIUS, self.X2, self.X3
        self._label("Map field (classes)", X3 - 50, 16, bold=True)
        cats = list(view.categories)
        ys = {label: class_y(k) for k, label in enumerate(classes)}
        link_id, link_tone = _map_link(view)
        selected = view.selected_category
        for j in f2_idx:
            cat = cats[j]
            label = view.class_of.get(cat.id)
            if label not in ys or (selected is not None and cat.id != selected):
                continue
            if cat.id == link_id:
                pen = QPen(QColor(t.states[link_tone]), 3.0)
                if link_tone == "rejected":
                    pen.setStyle(Qt.PenStyle.DashLine)
            else:
                color = category_color(label)
                color.setAlpha(200 if selected is not None else 90)
                pen = QPen(color, 1.4)
            start = X2 + self.MAP_START
            scene.addLine(start, f2_y[j], X3 - R - 2, ys[label], pen)
            port = QPen(pen.color(), 1.0)
            scene.addEllipse(start - 2, f2_y[j] - 2, 4, 4, port, QBrush(pen.color()))
        target = view.sample_label(view.current_input) if view.current_input is not None else None
        for label, y in ys.items():
            ring = QPen(QColor(t.current), 3) if label == target else QPen(QColor(t.f2_pen), 1.2)
            node = scene.addEllipse(X3 - R - 2, y - R - 2, 2 * (R + 2), 2 * (R + 2), ring,
                                    QBrush(category_color(label)))
            n = sum(1 for c in view.class_of.values() if c == label)
            node.setToolTip(f"Class {label}: {n} categor{'y' if n == 1 else 'ies'} map to it"
                            + ("\nThe class of the point being processed" if label == target else ""))
            self._label(f"class {label}", X3 + R + 8, y, bold=label == target)
        raised = _tracked_vigilance(view)
        if raised is not None:
            self._label(f"match tracking: ρ = {raised:.3f}", X2 - 40, 32, color=QColor(t.states["rejected"]), size=8)
