from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainterPath, QPen
from PyQt6.QtWidgets import QGraphicsPathItem, QGraphicsRectItem

from gui.models import CategoryView, Dataset, ExecutionView
from gui.visualization.palette import BACKGROUND, CURRENT, STATE_COLORS, UNPROCESSED, category_color

INSPECT, ADD, REMOVE = "inspect", "add", "remove"
_HIT_RADIUS_PX = 9.0


class DatasetPlot(pg.PlotWidget):
    """Interactive 2-D view of the dataset, the categories and their regions.

    Interaction depends on the mode: INSPECT selects points/categories, ADD
    spawns a point where the user clicks, REMOVE deletes the clicked point.
    The plot only emits intents; the controller changes the data.
    """

    point_clicked = pyqtSignal(int)
    category_clicked = pyqtSignal(object)  # category id or None (empty space)
    add_requested = pyqtSignal(float, float)
    remove_requested = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent, background=BACKGROUND)
        item = self.getPlotItem()
        item.showGrid(x=True, y=True, alpha=0.12)
        item.setMenuEnabled(False)
        item.hideButtons()
        self._vb = item.getViewBox()
        self._vb.setAspectLocked(True)
        self._vb.disableAutoRange()
        self._vb.setLimits(xMin=-3.0, xMax=4.0, yMin=-3.0, yMax=4.0)
        self._vb.sigRangeChangedManually.connect(self._on_manual_range)
        for axis in ("left", "bottom"):
            item.getAxis(axis).enableAutoSIPrefix(False)
        self._auto_fit = True

        self._dataset: Optional[Dataset] = None
        self._fitted_for: Optional[Tuple[int, int]] = None
        self._view: Optional[ExecutionView] = None
        self._ax, self._ay = 0, 1
        self._mode = INSPECT
        self._hover: Optional[int] = None
        self._brushes: Dict[int, QBrush] = {}
        self._outlines: List[QGraphicsPathItem] = []
        self._labels: List[pg.TextItem] = []

        frame = QGraphicsRectItem(QRectF(0.0, 0.0, 1.0, 1.0))
        frame_pen = QPen(QColor("#3a3a3a"), 1.0)
        frame_pen.setCosmetic(True)
        frame.setPen(frame_pen)
        frame.setZValue(-5)
        self.addItem(frame)

        self._regions = pg.ImageItem()
        self._regions.setZValue(-10)
        self.addItem(self._regions)

        self._unprocessed = pg.ScatterPlotItem(
            size=9, pen=pg.mkPen(UNPROCESSED, width=1.2), brush=pg.mkBrush(150, 150, 150, 40)
        )
        self._processed = pg.ScatterPlotItem(size=10, pen=pg.mkPen(0, 0, 0, 160, width=0.8))
        self._current = pg.ScatterPlotItem(size=22, pen=pg.mkPen(CURRENT, width=2.5), brush=pg.mkBrush(None))
        self._selected = pg.ScatterPlotItem(size=26, pen=pg.mkPen("w", width=2), brush=pg.mkBrush(255, 255, 255, 30))
        self._hover_ring = pg.ScatterPlotItem(size=18, pen=pg.mkPen("w", width=1.5), brush=pg.mkBrush(None))
        # × at the centre of every category that holds more than one point
        self._centers = pg.ScatterPlotItem(size=17, symbol="x")
        self._centers.setZValue(12)  # above the points, below the current/selected/hover rings
        self.addItem(self._centers)
        scatters = (self._unprocessed, self._processed, self._current, self._selected, self._hover_ring)
        for z, scatter in zip((10, 11, 13, 14, 15), scatters):
            scatter.setZValue(z)
            self.addItem(scatter)

        self._hint = pg.TextItem("", color="#9a9a9a", anchor=(0.5, 0.5))
        self._hint.setZValue(30)
        self._hint.setPos(0.5, 0.5)
        self.addItem(self._hint)

        self.scene().sigMouseClicked.connect(self._on_click)
        self.scene().sigMouseMoved.connect(self._on_move)
        self._fit()

    # ------------------------------------------------------------------ API

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        cursors = {ADD: Qt.CursorShape.CrossCursor, REMOVE: Qt.CursorShape.PointingHandCursor}
        cursor = cursors.get(mode, Qt.CursorShape.ArrowCursor)
        self.viewport().setCursor(cursor)
        self._set_hover(None)

    def set_axes(self, ax: int, ay: int) -> None:
        self._ax, self._ay = ax, ay
        self._fit()
        self._redraw()

    def fit(self) -> None:
        self._auto_fit = True
        self._fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if getattr(self, "_auto_fit", False):
            self._fit()

    def _on_manual_range(self, *_args) -> None:
        self._auto_fit = False

    def update_view(self, view: ExecutionView) -> None:
        self._view = view
        ds = view.dataset
        identity = (ds.uid, ds.n_dims)
        self._dataset = ds
        if identity != self._fitted_for:
            self._fitted_for = identity
            self._auto_fit = True
            self._fit()
        self._redraw()

    # ------------------------------------------------------------ geometry

    def _axes(self) -> Tuple[int, int]:
        d = self._dataset.n_dims if self._dataset is not None else 2
        return min(self._ax, d - 1), min(self._ay, d - 1)

    def _coords(self) -> Tuple[np.ndarray, np.ndarray]:
        ds = self._dataset
        ax, ay = self._axes()
        xs = ds.data[:, ax]
        ys = ds.data[:, ay] if ds.n_dims > 1 else np.zeros(ds.n_samples)
        return xs, ys

    def _fit(self) -> None:
        ds = self._dataset
        ax, ay = self._axes()
        one_d = ds is not None and ds.n_dims == 1
        self.setLabel("bottom", f"x{ax + 1}")
        self.setLabel("left", "" if one_d else f"x{ay + 1}")
        # Fit the unit square with equal scale on both axes (aspect is locked).
        lo, hi = -0.04, 1.04
        span = hi - lo
        width, height = self._vb.width(), self._vb.height()
        if width <= 1 or height <= 1:
            self._vb.setRange(xRange=(lo, hi), yRange=(lo, hi), padding=0)
            return
        ratio = width / height
        x_span, y_span = (span * ratio, span) if ratio >= 1 else (span, span / ratio)
        self._vb.setRange(xRange=(0.5 - x_span / 2, 0.5 + x_span / 2),
                          yRange=(0.5 - y_span / 2, 0.5 + y_span / 2), padding=0)

    def _nearest(self, x: float, y: float) -> Optional[int]:
        ds = self._dataset
        if ds is None or ds.n_samples == 0:
            return None
        px, py = self._vb.viewPixelSize()
        if px <= 0 or py <= 0:
            return None
        xs, ys = self._coords()
        dist = np.hypot((xs - x) / px, (ys - y) / py)
        index = int(np.argmin(dist))
        return index if dist[index] <= _HIT_RADIUS_PX else None

    def _category_at(self, x: float, y: float) -> Optional[int]:
        view = self._view
        if view is None:
            return None
        ax, ay = self._axes()
        best, best_area = None, None
        axes, point = ([ax], [x]) if self._dataset.n_dims == 1 else ([ax, ay], [x, y])
        for cat in view.categories:
            if cat.shape is None or not cat.shape.contains(point, axes):
                continue
            area = cat.shape.area(axes)
            if best_area is None or area < best_area:
                best, best_area = cat.id, area
        return best

    # -------------------------------------------------------------- events

    def _to_view(self, scene_pos) -> Optional[QPointF]:
        if not self._vb.sceneBoundingRect().contains(scene_pos):
            return None
        return self._vb.mapSceneToView(scene_pos)

    def _on_click(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or event.double():
            return
        pos = self._to_view(event.scenePos())
        if pos is None or self._dataset is None:
            return
        x, y = pos.x(), pos.y()
        hit = self._nearest(x, y)
        if self._mode == ADD:
            if self._view is not None and self._view.can_add_points:
                self.add_requested.emit(float(np.clip(x, 0, 1)), float(np.clip(y, 0, 1)))
        elif self._mode == REMOVE:
            if hit is not None:
                self._set_hover(None)
                self.remove_requested.emit(hit)
        elif hit is not None:
            self.point_clicked.emit(hit)
        else:
            self.category_clicked.emit(self._category_at(x, y))
        event.accept()

    def _on_move(self, scene_pos) -> None:
        pos = self._to_view(scene_pos)
        if pos is None or self._mode == ADD:
            self._set_hover(None)
            return
        self._set_hover(self._nearest(pos.x(), pos.y()))

    def _set_hover(self, index: Optional[int]) -> None:
        if index == self._hover:
            return
        self._hover = index
        ds = self._dataset
        if index is None or ds is None or index >= ds.n_samples:
            self._hover_ring.setData(x=[], y=[])
            self.setToolTip("")
            return
        xs, ys = self._coords()
        color = STATE_COLORS["rejected"] if self._mode == REMOVE else "#ffffff"
        self._hover_ring.setPen(pg.mkPen(color, width=2 if self._mode == REMOVE else 1.5))
        self._hover_ring.setData(x=[xs[index]], y=[ys[index]])
        coords = ", ".join(f"{v:.2f}" for v in ds.data[index][:4])
        action = "Click to remove" if self._mode == REMOVE else "Click to inspect"
        self.setToolTip(f"Point #{index + 1} ({coords})\n{action}")

    # ------------------------------------------------------------- drawing

    def _brush(self, category_id: int) -> QBrush:
        brush = self._brushes.get(category_id)
        if brush is None:
            brush = self._brushes[category_id] = pg.mkBrush(category_color(category_id))
        return brush

    def _redraw(self) -> None:
        ds, view = self._dataset, self._view
        if ds is None or view is None:
            return
        n = ds.n_samples
        xs, ys = self._coords()
        self._hint.setText(self._hint_text(view))

        ids = np.full(n, -1, dtype=int)
        for index, cid in view.assignments.items():
            if index < n:
                ids[index] = cid
        un = np.flatnonzero(ids < 0)
        pr = np.flatnonzero(ids >= 0)
        self._unprocessed.setData(x=xs[un], y=ys[un])
        self._processed.setData(x=xs[pr], y=ys[pr], brush=[self._brush(view.color_index(int(c))) for c in ids[pr]])

        self._ring(self._current, view.current_input, xs, ys)
        self._ring(self._selected, view.selected_sample, xs, ys)
        if self._hover is not None and self._hover >= n:
            self._set_hover(None)

        self._draw_regions(view)
        self._draw_shapes(view)
        self._draw_centers(view)

    def _draw_centers(self, view: ExecutionView) -> None:
        ax, ay = self._axes()
        one_d = self._dataset.n_dims == 1
        xs, ys, brushes, pens = [], [], [], []
        for cat in view.categories:
            if cat.shape is None or cat.n_points <= 1:  # a lone point is its own centre; the × would hide it
                continue
            mid = cat.shape.midpoint
            xs.append(float(mid[ax]))
            ys.append(0.0 if one_d else float(mid[ay]))
            color = category_color(view.color_index(cat.id))
            brushes.append(pg.mkBrush(color.lighter(135)))
            pens.append(pg.mkPen("#ffffff" if cat.id == view.selected_category else "#000000", width=1.6))
        self._centers.setData(x=xs, y=ys, brush=brushes, pen=pens)

    def _hint_text(self, view: ExecutionView) -> str:
        if view.n_inputs:
            return ""
        if self._mode == ADD:
            return "Click anywhere to add a point"
        return "No points yet. Pick the ⊕ tool and click here to add some,\nor load / generate a dataset."

    @staticmethod
    def _ring(item: pg.ScatterPlotItem, index: Optional[int], xs: np.ndarray, ys: np.ndarray) -> None:
        if index is not None and 0 <= index < len(xs):
            item.setData(x=[xs[index]], y=[ys[index]])
        else:
            item.setData(x=[], y=[])

    def _draw_regions(self, view: ExecutionView) -> None:
        labels = view.regions
        if labels is None or self._axes() != (0, 1):
            self._regions.setVisible(False)
            return
        max_id = max(int(labels.max()), 0)
        table = np.zeros((max_id + 2, 4), dtype=np.ubyte)  # last row = "no category" (transparent)
        for cid in range(max_id + 1):
            color = category_color(view.color_index(cid)).lighter(115)
            table[cid] = (color.red(), color.green(), color.blue(), 62)
        rgba = table[np.where(labels >= 0, labels, max_id + 1)]
        self._regions.setImage(rgba, autoLevels=False)
        self._regions.setRect(QRectF(0.0, 0.0, 1.0, 1.0))
        self._regions.setVisible(True)

    def _draw_shapes(self, view: ExecutionView) -> None:
        ax, ay = self._axes()
        one_d = self._dataset.n_dims == 1
        shaped = [c for c in view.categories if c.shape is not None]
        while len(self._outlines) < len(shaped):
            outline = QGraphicsPathItem()
            outline.setZValue(1)
            self.addItem(outline)
            label = pg.TextItem("", anchor=(0, 0))
            label.setZValue(2)
            self.addItem(label)
            self._outlines.append(outline)
            self._labels.append(label)
        for outline, label in zip(self._outlines[len(shaped):], self._labels[len(shaped):]):
            outline.setVisible(False)
            label.setVisible(False)

        for cat, outline, label in zip(shaped, self._outlines, self._labels):
            shape = cat.shape
            path = QPainterPath()
            if one_d:
                x0, x1 = float(shape.lower[ax]), float(shape.upper[ax])
                path.addRect(QRectF(x0, -0.02, x1 - x0, 0.04))
                label.setAnchor((0, 0))
                label.setPos(x0, 0.02)
            elif shape.kind in ("sphere", "ellipse"):
                cx, cy = float(shape.center[ax]), float(shape.center[ay])
                if shape.kind == "sphere":
                    rx = ry = shape.radius
                else:
                    rx, ry = float(shape.radii[ax]), float(shape.radii[ay])
                path.addEllipse(QPointF(cx, cy), rx, ry)
                label.setAnchor((0.5, 1))
                label.setPos(cx, cy + ry)
            else:
                x0, x1 = float(shape.lower[ax]), float(shape.upper[ax])
                y0, y1 = float(shape.lower[ay]), float(shape.upper[ay])
                path.addRect(QRectF(x0, y0, x1 - x0, y1 - y0))
                label.setAnchor((0, 0))
                label.setPos(x0, y1)
            outline.setPath(path)
            outline.setPen(self._outline_pen(cat, view))
            fill = category_color(view.color_index(cat.id))
            fill.setAlpha(0 if view.regions is not None else 22)
            outline.setBrush(QBrush(fill))
            outline.setVisible(True)
            label.setText(f"C{cat.id}")
            label.setColor(category_color(view.color_index(cat.id)))
            label.setVisible(True)

    @staticmethod
    def _outline_pen(cat: CategoryView, view: ExecutionView) -> QPen:
        state = view.category_states.get(cat.id)
        if cat.id == view.selected_category:
            pen = QPen(QColor("#ffffff"), 2.6)
        elif state in STATE_COLORS:
            pen = QPen(QColor(STATE_COLORS[state]), 2.6)
            if state != "resonant":
                pen.setStyle(Qt.PenStyle.DashLine)
        else:
            pen = QPen(category_color(view.color_index(cat.id)), 1.4)
        pen.setCosmetic(True)
        return pen
