from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainterPath, QPen
from PyQt6.QtWidgets import QGraphicsPathItem, QGraphicsRectItem

from gui.models import CategoryShape, CategoryView, Dataset, ExecutionView, Probe, class_name
from gui.visualization.palette import category_color, qcolor, theme

INSPECT, ADD, REMOVE = "inspect", "add", "remove"
_HIT_RADIUS_PX = 9.0


class DatasetPlot(pg.PlotWidget):
    """Interactive 2-D view of the dataset, the categories and their regions.

    Interaction depends on the mode: INSPECT selects points/categories, ADD
    spawns a point where the user clicks, REMOVE deletes the clicked point.
    In 2-D, dragging with the right button from a category (or anywhere while
    a category is selected) probes it: an arrow follows the cursor and
    `show_probe` labels it with the category's choice and match there.
    The plot only emits intents; the controller changes the data.
    """

    point_clicked = pyqtSignal(int)
    category_clicked = pyqtSignal(object)  # category id or None (empty space)
    add_requested = pyqtSignal(float, float)
    view_rect_changed = pyqtSignal(float, float, float, float)  # x0, x1, y0, y1 of the visible area (debounced)
    remove_requested = pyqtSignal(int)
    probe_moved = pyqtSignal(int, object)  # category id, input point (tuple) under the cursor
    probe_finished = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent, background=theme().plot_bg)
        item = self.getPlotItem()
        item.showGrid(x=True, y=True, alpha=0.12)
        item.setMenuEnabled(False)
        item.hideButtons()
        self._vb = item.getViewBox()
        self._vb.setAspectLocked(True)
        self._vb.disableAutoRange()
        self._unbounded = False
        self._apply_limits()
        self._range_timer = QTimer(self)
        self._range_timer.setSingleShot(True)
        self._range_timer.setInterval(120)
        self._range_timer.timeout.connect(self._emit_view_rect)
        self._vb.sigRangeChanged.connect(lambda *_: self._range_timer.start())
        self._vb.sigRangeChangedManually.connect(self._on_manual_range)
        for axis in ("left", "bottom"):
            item.getAxis(axis).enableAutoSIPrefix(False)
        self._auto_fit = True

        self._dataset: Optional[Dataset] = None
        self._fitted_for: Optional[Tuple[int, int, bool]] = None
        self._view: Optional[ExecutionView] = None
        self._ax, self._ay = 0, 1
        self._mode = INSPECT
        self._hover: Optional[int] = None
        self._brushes: Dict[int, QBrush] = {}
        self._outlines: List[QGraphicsPathItem] = []
        self._reaches: List[QGraphicsPathItem] = []  # dotted lower-vigilance outlines (dual vigilance)
        self._labels: List[pg.TextItem] = []

        self._frame = QGraphicsRectItem(QRectF(0.0, 0.0, 1.0, 1.0))  # the unit box, shown in bounded mode
        self._frame.setZValue(-5)
        self.addItem(self._frame)

        self._regions = pg.ImageItem()
        self._regions.setZValue(-10)
        self.addItem(self._regions)

        self._unprocessed = pg.ScatterPlotItem(size=9)
        self._processed = pg.ScatterPlotItem(size=10)
        self._current = pg.ScatterPlotItem(size=22, brush=pg.mkBrush(None))
        self._selected = pg.ScatterPlotItem(size=26)
        self._hover_ring = pg.ScatterPlotItem(size=18, brush=pg.mkBrush(None))
        # × at the centre of every category that holds more than one point
        self._centers = pg.ScatterPlotItem(size=17, symbol="x")
        self._centers.setZValue(12)  # above the points, below the current/selected/hover rings
        self.addItem(self._centers)
        scatters = (self._unprocessed, self._processed, self._current, self._selected, self._hover_ring)
        for z, scatter in zip((10, 11, 13, 14, 15), scatters):
            scatter.setZValue(z)
            self.addItem(scatter)

        self._probe_cat: Optional[int] = None
        self._probe_pos: Tuple[float, float] = (0.0, 0.0)
        self._probe_line = QGraphicsPathItem()
        self._probe_head = QGraphicsPathItem()
        for item in (self._probe_line, self._probe_head):
            item.setZValue(20)
            item.setVisible(False)
            self.addItem(item)
        self._probe_label = pg.TextItem("", anchor=(-0.04, 1.08))
        self._probe_label.setZValue(31)
        self._probe_label.setVisible(False)
        self.addItem(self._probe_label)

        self._hint = pg.TextItem("", anchor=(0.5, 0.5))
        self._hint.setZValue(30)
        self._hint.setPos(0.5, 0.5)
        self.addItem(self._hint)

        self._style_items()
        self.scene().sigMouseClicked.connect(self._on_click)
        self.scene().sigMouseMoved.connect(self._on_move)
        self._fit()

    def _style_items(self) -> None:
        """Colours that do not depend on the data, taken from the active theme."""
        t = theme()
        self.setBackground(t.plot_bg)
        item = self.getPlotItem()
        for axis in ("left", "bottom"):
            item.getAxis(axis).setPen(t.axis)
            item.getAxis(axis).setTextPen(t.axis)
        frame_pen = QPen(QColor(t.frame), 1.0)
        frame_pen.setCosmetic(True)
        self._frame.setPen(frame_pen)
        self._unprocessed.setPen(pg.mkPen(t.unprocessed, width=1.2))
        self._unprocessed.setBrush(pg.mkBrush(qcolor(t.unprocessed_fill)))
        self._processed.setPen(pg.mkPen(qcolor(t.point_outline), width=0.8))
        self._current.setPen(pg.mkPen(t.current, width=2.5))
        self._selected.setPen(pg.mkPen(t.selection, width=2))
        self._selected.setBrush(pg.mkBrush(qcolor(t.selection_fill)))
        self._hover_ring.setPen(pg.mkPen(t.hover, width=1.5))
        self._hint.setColor(t.muted)

    # ------------------------------------------------------------------ API

    def apply_theme(self) -> None:
        """Repaint everything in the active theme's colours."""
        self._brushes.clear()
        self._style_items()
        self._redraw()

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
        identity = (ds.uid, ds.n_dims, view.unbounded)
        self._dataset = ds
        if view.unbounded != self._unbounded:
            self._unbounded = view.unbounded
            self._frame.setVisible(not view.unbounded)
            self._apply_limits()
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
        # Fit the unit square (bounded) or the data (unbounded) with equal scale on both axes.
        x_lo, x_hi, y_lo, y_hi = self._content_bounds()
        span = max(x_hi - x_lo, y_hi - y_lo) * 1.08
        cx, cy = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2
        width, height = self._vb.width(), self._vb.height()
        ratio = width / height if width > 1 and height > 1 else 1.0
        x_span, y_span = (span * ratio, span) if ratio >= 1 else (span, span / ratio)
        self._vb.setRange(xRange=(cx - x_span / 2, cx + x_span / 2),
                          yRange=(cy - y_span / 2, cy + y_span / 2), padding=0)

    def _content_bounds(self) -> Tuple[float, float, float, float]:
        ds = self._dataset
        if not self._unbounded or ds is None or ds.n_samples == 0:
            return 0.0, 1.0, 0.0, 1.0
        xs, ys = self._coords()
        x_lo, x_hi, y_lo, y_hi = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
        size = max(x_hi - x_lo, y_hi - y_lo, 1e-9)
        if size < 1e-6:  # a single point (or identical points): show a unit-sized area around it
            size = 1.0
        x_pad = (size - (x_hi - x_lo)) / 2
        y_pad = (size - (y_hi - y_lo)) / 2
        return x_lo - x_pad, x_hi + x_pad, y_lo - y_pad, y_hi + y_pad

    def _apply_limits(self) -> None:
        if self._unbounded:
            self._vb.setLimits(xMin=None, xMax=None, yMin=None, yMax=None, minXRange=1e-6, minYRange=1e-6)
        else:
            self._vb.setLimits(xMin=-3.0, xMax=4.0, yMin=-3.0, yMax=4.0)

    def _emit_view_rect(self) -> None:
        (x0, x1), (y0, y1) = self._vb.viewRange()
        self.view_rect_changed.emit(float(x0), float(x1), float(y0), float(y1))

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
                if not self._unbounded:
                    x, y = float(np.clip(x, 0, 1)), float(np.clip(y, 0, 1))
                self.add_requested.emit(float(x), float(y))
        elif self._mode == REMOVE:
            if hit is not None:
                self._set_hover(None)
                self.remove_requested.emit(hit)
        elif hit is not None:
            self.point_clicked.emit(hit)
        else:
            self.category_clicked.emit(self._category_at(x, y))
        event.accept()

    def _view_pos(self, event) -> Optional[QPointF]:
        return self._to_view(self.mapToScene(event.position().toPoint()))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton and self._can_probe():
            pos = self._view_pos(event)
            if pos is not None:
                cid = self._category_at(pos.x(), pos.y())
                if cid is None and self._view is not None:
                    cid = self._view.selected_category
                if cid is not None:
                    self._probe_cat = cid
                    self.viewport().setCursor(Qt.CursorShape.CrossCursor)
                    self._probe_to(pos.x(), pos.y())
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._probe_cat is not None:
            pos = self._view_pos(event)
            if pos is not None:
                self._probe_to(pos.x(), pos.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._probe_cat is not None and event.button() == Qt.MouseButton.RightButton:
            self.end_probe()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def end_probe(self) -> None:
        if self._probe_cat is None:
            return
        self._probe_cat = None
        for item in (self._probe_line, self._probe_head, self._probe_label):
            item.setVisible(False)
        self.set_mode(self._mode)  # restore the mode's cursor
        self.probe_finished.emit()

    @property
    def probing(self) -> Optional[int]:
        """Category being probed, or None."""
        return self._probe_cat

    def _can_probe(self) -> bool:
        return self._dataset is not None and self._dataset.n_dims == 2 and self._view is not None

    def _probe_to(self, x: float, y: float) -> None:
        self._probe_pos = (x, y)
        ax, ay = self._axes()
        point = [0.0, 0.0]
        point[ax], point[ay] = x, y
        self._draw_probe_arrow(QColor(theme().selection))
        self.probe_moved.emit(self._probe_cat, tuple(point))

    def show_probe(self, probe: Optional[Probe]) -> None:
        """Label the probe arrow with the category's choice and match at the cursor."""
        if self._probe_cat is None or probe is None or self._view is None:
            self._probe_label.setVisible(False)
            return
        t = theme()
        color = {"learn": t.states["resonant"], "join": t.states["active"], "reject": t.states["rejected"]}[
            probe.verdict]
        self._draw_probe_arrow(QColor(color))
        view = self._view
        name_color = category_color(view.color_index(probe.category_id)).name()
        if view.supervised:
            rho = "ρ̄"
            if probe.verdict == "learn":
                test, verdict = f"≥ {rho} {probe.vigilance:.3f}", f"a {class_name(probe.label)} point here joins it"
            else:
                test, verdict = f"&lt; {rho} {probe.vigilance:.3f}", "too far: rejected"
        elif probe.verdict == "learn":
            test, verdict = f"≥ ρ {probe.vigilance:.3f}", "learns the point"
        elif probe.verdict == "join":
            test, verdict = f"≥ ρ<sub>lb</sub> {probe.lower_vigilance:.3f}", "new category in its cluster"
        else:
            threshold = probe.lower_vigilance if probe.lower_vigilance is not None else probe.vigilance
            sub = "<sub>lb</sub>" if probe.lower_vigilance is not None else ""
            test, verdict = f"&lt; ρ{sub} {threshold:.3f}", "rejected"
        self._probe_label.setHtml(
            f"<div style='color:{t.text}; font-size:12px'>"
            f"<b style='color:{name_color}'>{view.category_name(probe.category_id)}</b><br>"
            f"choice T = <b>{probe.choice:.3f}</b> "
            f"<span style='color:{t.muted}'>(rank {probe.rank} of {probe.n_categories})</span><br>"
            f"match M = <b>{probe.match:.3f}</b> {test}<br>"
            f"<b style='color:{color}'>→ {verdict}</b></div>"
        )
        self._probe_label.fill = pg.mkBrush(qcolor(t.probe_bg))
        self._probe_label.border = pg.mkPen(color, width=1.2)
        self._probe_label.setPos(*self._probe_pos)
        self._probe_label.setVisible(True)

    def _draw_probe_arrow(self, color: QColor) -> None:
        view, cid = self._view, self._probe_cat
        cat = next((c for c in view.categories if c.id == cid), None) if view is not None else None
        if cat is None or cat.shape is None:
            self._probe_line.setVisible(False)
            self._probe_head.setVisible(False)
            return
        ax, ay = self._axes()
        sx, sy = float(cat.shape.midpoint[ax]), float(cat.shape.midpoint[ay])
        x, y = self._probe_pos
        line = QPainterPath(QPointF(sx, sy))
        line.lineTo(QPointF(x, y))
        pen = QPen(color, 2.0)
        pen.setCosmetic(True)
        pen.setStyle(Qt.PenStyle.DashLine)
        self._probe_line.setPen(pen)
        self._probe_line.setPath(line)
        self._probe_line.setVisible(True)
        px, py = self._vb.viewPixelSize()
        dx, dy = (x - sx) / px, (y - sy) / py  # in pixels
        length = float(np.hypot(dx, dy))
        if px <= 0 or py <= 0 or length < 1:
            self._probe_head.setVisible(False)
            return
        ux, uy = dx / length, dy / length
        size, half = min(13.0, length), 5.5
        base = (x - size * ux * px, y - size * uy * py)
        head = QPainterPath(QPointF(x, y))
        head.lineTo(QPointF(base[0] - half * uy * px, base[1] + half * ux * py))
        head.lineTo(QPointF(base[0] + half * uy * px, base[1] - half * ux * py))
        head.closeSubpath()
        self._probe_head.setPen(QPen(Qt.PenStyle.NoPen))
        self._probe_head.setBrush(QBrush(color))
        self._probe_head.setPath(head)
        self._probe_head.setVisible(True)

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
        color = theme().states["rejected"] if self._mode == REMOVE else theme().hover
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
        self._draw_unprocessed(view, un, xs, ys)
        brushes = [self._brush(view.color_index(int(c))) for c in ids[pr]]
        if view.supervised:  # test points (no class of their own) show their predicted class as a diamond
            symbols = ["d" if ds.labels[i] < 0 else "o" for i in pr]
            self._processed.setData(x=xs[pr], y=ys[pr], brush=brushes, symbol=symbols)
        else:
            self._processed.setData(x=xs[pr], y=ys[pr], brush=brushes, symbol="o")

        self._ring(self._current, view.current_input, xs, ys)
        self._ring(self._selected, view.selected_sample, xs, ys)
        if self._hover is not None and self._hover >= n:
            self._set_hover(None)

        self._draw_regions(view)
        if self._probe_cat is not None and all(c.id != self._probe_cat for c in view.categories):
            self.end_probe()
        self._draw_shapes(view)
        self._draw_reaches(view)
        self._draw_centers(view)

    def _draw_unprocessed(self, view: ExecutionView, indices: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> None:
        """Points not presented yet: grey, or (supervised) a hollow ring in the colour of their class."""
        t = theme()
        labels = self._dataset.labels[indices]
        if not view.supervised or not np.any(labels >= 0):
            self._unprocessed.setData(x=xs[indices], y=ys[indices], pen=pg.mkPen(t.unprocessed, width=1.2),
                                      brush=pg.mkBrush(qcolor(t.unprocessed_fill)), symbol="o")
            return
        grey_pen, grey_brush = pg.mkPen(t.unprocessed, width=1.2), pg.mkBrush(qcolor(t.unprocessed_fill))
        pens, brushes, symbols = [], [], []
        for label in labels:
            if label < 0:
                pens.append(grey_pen)
                brushes.append(grey_brush)
                symbols.append("d")
            else:
                color = category_color(int(label))
                fill = QColor(color)
                fill.setAlpha(t.ring_fill_alpha)
                pens.append(pg.mkPen(color, width=1.8))
                brushes.append(pg.mkBrush(fill))
                symbols.append("o")
        self._unprocessed.setData(x=xs[indices], y=ys[indices], pen=pens, brush=brushes, symbol=symbols)

    def _draw_centers(self, view: ExecutionView) -> None:
        ax, ay = self._axes()
        one_d = self._dataset.n_dims == 1
        xs, ys, brushes, pens = [], [], [], []
        t = theme()
        for cat in view.categories:
            if cat.shape is None or cat.n_points <= 1:  # a lone point is its own centre; the × would hide it
                continue
            mid = cat.shape.midpoint
            xs.append(float(mid[ax]))
            ys.append(0.0 if one_d else float(mid[ay]))
            color = category_color(view.color_index(cat.id))
            brushes.append(pg.mkBrush(color.lighter(t.center_lighter)))
            pens.append(pg.mkPen(t.selection if cat.id == view.selected_category else t.center_outline, width=1.6))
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
        if labels is None or view.region_rect is None or self._axes() != (0, 1):
            self._regions.setVisible(False)
            return
        max_id = max(int(labels.max()), 0)
        # rows 2·id (the category learns there) and 2·id + 1 (only passes the lower vigilance: faded);
        # the last row is "no category" (transparent)
        table = np.zeros((2 * max_id + 3, 4), dtype=np.ubyte)
        t = theme()
        for cid in range(max_id + 1):
            color = category_color(view.color_index(cid)).lighter(t.region_lighter)
            table[2 * cid] = (color.red(), color.green(), color.blue(), t.region_alpha)
            table[2 * cid + 1] = (color.red(), color.green(), color.blue(), t.region_faded_alpha)
        learns = view.region_learns if view.region_learns is not None else np.ones(labels.shape, dtype=bool)
        rgba = table[np.where(labels >= 0, 2 * labels + (~learns).astype(int), 2 * max_id + 2)]
        self._regions.setImage(rgba, autoLevels=False)
        x0, x1, y0, y1 = view.region_rect
        self._regions.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))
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
            path = self._path(shape, ax, ay, one_d)
            if one_d:
                label.setAnchor((0, 0))
                label.setPos(float(shape.lower[ax]), 0.02)
            elif shape.kind in ("sphere", "ellipse"):
                label.setAnchor((0.5, 1))
                label.setPos(float(shape.center[ax]), float(shape.upper[ay]))
            else:
                label.setAnchor((0, 0))
                label.setPos(float(shape.lower[ax]), float(shape.upper[ay]))
            outline.setPath(path)
            outline.setPen(self._outline_pen(cat, view))
            fill = category_color(view.color_index(cat.id))
            fill.setAlpha(0 if view.regions is not None else theme().shape_fill_alpha)
            outline.setBrush(QBrush(fill))
            outline.setVisible(True)
            label.setText(f"C{cat.id}")
            label.setColor(category_color(view.color_index(cat.id)))
            label.setVisible(True)

    def _draw_reaches(self, view: ExecutionView) -> None:
        """Dotted outline of where each category's cluster still takes a point (lower vigilance ρ_lb)."""
        ax, ay = self._axes()
        one_d = self._dataset.n_dims == 1
        # in regions mode the faded region shading shows the lower vigilance instead
        reaching = [c for c in view.categories if c.reach is not None] if view.regions is None else []
        while len(self._reaches) < len(reaching):
            item = QGraphicsPathItem()
            item.setZValue(0.5)  # below the category outlines
            item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            self.addItem(item)
            self._reaches.append(item)
        for item in self._reaches[len(reaching):]:
            item.setVisible(False)
        states = theme().states
        for cat, item in zip(reaching, self._reaches):
            state = view.category_states.get(cat.id)
            if cat.id == view.selected_category:
                color, width = QColor(theme().selection), 1.6
            elif state in states:
                color, width = QColor(states[state]), 1.6
            else:
                color, width = category_color(view.color_index(cat.id)), 1.0
                color.setAlpha(theme().reach_alpha)
            pen = QPen(color, width)
            pen.setStyle(Qt.PenStyle.DotLine)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setPath(self._path(cat.reach, ax, ay, one_d))
            item.setVisible(True)

    @staticmethod
    def _path(shape: CategoryShape, ax: int, ay: int, one_d: bool) -> QPainterPath:
        """Outline of a shape projected onto the plotted axes (a thin bar in 1-D)."""
        path = QPainterPath()
        if one_d:
            x0, x1 = float(shape.lower[ax]), float(shape.upper[ax])
            path.addRect(QRectF(x0, -0.02, x1 - x0, 0.04))
        elif shape.kind in ("sphere", "ellipse"):
            cx, cy = float(shape.center[ax]), float(shape.center[ay])
            rx, ry = (shape.radius, shape.radius) if shape.kind == "sphere" else (shape.radii[ax], shape.radii[ay])
            path.addEllipse(QPointF(cx, cy), float(rx), float(ry))
        else:
            x0, x1 = float(shape.lower[ax]), float(shape.upper[ax])
            y0, y1 = float(shape.lower[ay]), float(shape.upper[ay])
            path.addRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        return path

    @staticmethod
    def _outline_pen(cat: CategoryView, view: ExecutionView) -> QPen:
        state = view.category_states.get(cat.id)
        states = theme().states
        if cat.id == view.selected_category:
            pen = QPen(QColor(theme().selection), 2.6)
        elif state in states:
            pen = QPen(QColor(states[state]), 2.6)
            if state != "resonant":
                pen.setStyle(Qt.PenStyle.DashLine)
        else:
            pen = QPen(category_color(view.color_index(cat.id)), 1.4)
        pen.setCosmetic(True)
        return pen
