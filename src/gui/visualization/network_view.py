from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPen
from PyQt6.QtWidgets import QGraphicsEllipseItem, QGraphicsScene, QGraphicsView

from gui.models import ExecutionView
from gui.visualization.palette import STATE_COLORS, category_color

_TEXT = QColor("#cfcfcf")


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


class NetworkView(QGraphicsView):
    """F1 (input) and F2 (category) layers with their connections."""

    category_selected = pyqtSignal(int)

    MAX_F1 = 24
    MAX_F2 = 20
    X1, X2 = 90.0, 430.0
    RADIUS, DY, TOP = 9.0, 28.0, 56.0

    def __init__(self, parent=None) -> None:
        self._scene = QGraphicsScene()
        super().__init__(self._scene, parent)
        self._view: Optional[ExecutionView] = None
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QBrush(QColor("#0b0b0b")))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)

    def update_view(self, view: ExecutionView) -> None:
        self._view = view
        self._rebuild()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        rect = self._scene.sceneRect()
        if not rect.isEmpty():
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def _emit_later(self, category_id: int) -> None:
        QTimer.singleShot(0, lambda: self.category_selected.emit(category_id))

    def _label(self, text: str, x: float, y: float, align_right: bool = False, bold=False) -> None:
        item = self._scene.addSimpleText(text)
        item.setBrush(QBrush(_TEXT))
        font = item.font()
        font.setPointSize(9)
        font.setBold(bold)
        item.setFont(font)
        width = item.boundingRect().width()
        item.setPos(x - width if align_right else x, y - item.boundingRect().height() / 2)

    def _coded_input(self, view: ExecutionView) -> Optional[np.ndarray]:
        ds, cur = view.dataset, view.current_input
        if ds is None or cur is None or not 0 <= cur < ds.n_samples:
            return None
        x = ds.data[cur]
        coded = np.concatenate([x, 1.0 - x]) if view.complement_coded else x
        return coded if len(coded) == view.input_size else None

    def _rebuild(self) -> None:
        scene = self._scene
        scene.clear()
        view = self._view
        if view is None or view.input_size == 0:
            self._label("No dataset loaded", 20, 20)
            scene.setSceneRect(scene.itemsBoundingRect().adjusted(-20, -20, 20, 20))
            self._fit()
            return

        X1, X2, R, DY, TOP = self.X1, self.X2, self.RADIUS, self.DY, self.TOP
        n_in = view.input_size
        cats = list(view.categories)
        f1_idx, f1_gap = _visible(n_in, self.MAX_F1)
        f2_idx, f2_gap = _visible(len(cats), self.MAX_F2)
        f1_slots = len(f1_idx) + (1 if f1_gap is not None else 0)
        f2_slots = len(f2_idx) + (1 if f2_gap is not None else 0) + 1
        height = max(f1_slots, f2_slots) * DY

        def slot(pos: int, gap: Optional[int]) -> int:
            return pos + (1 if gap is not None and pos >= gap else 0)

        def y_of(slots: int, s: int) -> float:
            return TOP + (height - slots * DY) / 2 + s * DY + DY / 2

        f1_y = {i: y_of(f1_slots, slot(p, f1_gap)) for p, i in enumerate(f1_idx)}
        f2_y = {j: y_of(f2_slots, slot(p, f2_gap)) for p, j in enumerate(f2_idx)}
        unc_y = y_of(f2_slots, f2_slots - 1)

        self._label(f"F1 · Input layer ({n_in} nodes)", X1 - 70, 20, bold=True)
        self._label(f"F2 · Category layer ({len(cats)} committed)", X2 - 70, 20, bold=True)

        for j in f2_idx:
            cat = cats[j]
            color = category_color(cat.id)
            for i in f1_idx:
                w = float(cat.weight[i]) if i < len(cat.weight) else 0.0
                c = QColor(color)
                c.setAlpha(int(25 + 215 * max(0.0, min(1.0, w))))
                scene.addLine(X1 + R, f1_y[i], X2 - R, f2_y[j], QPen(c, 0.5 + 2.0 * w))
        faint = QPen(QColor(120, 120, 120, 40), 0.6, Qt.PenStyle.DotLine)
        for i in f1_idx:
            scene.addLine(X1 + R, f1_y[i], X2 - R, unc_y, faint)

        coded = self._coded_input(view)
        half = n_in // 2
        for i in f1_idx:
            fill = QColor("#4e7ab0")
            fill.setAlpha(int(50 + 205 * coded[i]) if coded is not None else 90)
            node = scene.addEllipse(X1 - R, f1_y[i] - R, 2 * R, 2 * R, QPen(QColor("#6f8fb8"), 1.2), QBrush(fill))
            node.setToolTip(f"F1 node {i + 1}" + (f"\nvalue = {coded[i]:.3f}" if coded is not None else ""))
            name = f"¬x{i - half + 1}" if view.complement_coded and i >= half else f"x{i + 1}"
            self._label(name, X1 - R - 6, f1_y[i], align_right=True)
        if f1_gap is not None:
            self._label("⋮", X1 - 4, y_of(f1_slots, f1_gap))

        for j in f2_idx:
            cat = cats[j]
            state = view.category_states.get(cat.id)
            if cat.id == view.selected_category:
                pen = QPen(QColor("white"), 3)
            elif state in STATE_COLORS:
                pen = QPen(QColor(STATE_COLORS[state]), 3)
            else:
                pen = QPen(QColor("#222222"), 1.2)
            node = _CategoryNode(X2, f2_y[j], R + 2, cat.id, self._emit_later)
            node.setPen(pen)
            node.setBrush(QBrush(category_color(cat.id)))
            node.setToolTip(f"Category {cat.id} (committed)\nw = {np.round(cat.weight, 3).tolist()}")
            scene.addItem(node)
            suffix = f"  [{state}]" if state else ""
            self._label(f"C{cat.id}{suffix}", X2 + R + 8, f2_y[j])
        if f2_gap is not None:
            self._label("⋮", X2 - 4, y_of(f2_slots, f2_gap))

        unc = scene.addEllipse(X2 - R - 2, unc_y - R - 2, 2 * (R + 2), 2 * (R + 2), QPen(QColor("#777777"), 1.5, Qt.PenStyle.DashLine), QBrush(Qt.BrushStyle.NoBrush))
        unc.setToolTip("Uncommitted node (all weights = 1)")
        self._label("new (uncommitted)", X2 + R + 8, unc_y)

        scene.setSceneRect(QRectF(0, 0, X2 + 190, TOP + height + 30))
        self._fit()
