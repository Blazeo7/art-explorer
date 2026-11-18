from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal

from gui.models import Dataset, ExecutionView
from gui.visualization.palette import category_color


class DatasetPlot(pg.PlotWidget):
    """2-D scatter view of the dataset and its classification state."""

    sample_clicked = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent, background="#0b0b0b")
        item = self.getPlotItem()
        item.showGrid(x=True, y=True, alpha=0.15)
        item.setMenuEnabled(False)

        self._dataset: Optional[Dataset] = None
        self._view: Optional[ExecutionView] = None
        self._ax, self._ay = 0, 1
        self._brushes: Dict[int, object] = {}
        self._boxes: List[pg.PlotCurveItem] = []

        self._unprocessed = pg.ScatterPlotItem(size=9, pen=pg.mkPen(150, 150, 150, 220), brush=pg.mkBrush(150, 150, 150, 50))
        self._processed = pg.ScatterPlotItem(size=10, pen=pg.mkPen(None))
        self._current = pg.ScatterPlotItem(size=22, symbol="o", pen=pg.mkPen("#ffd54a", width=2.5), brush=pg.mkBrush(None))
        self._selected = pg.ScatterPlotItem(size=17, symbol="s", pen=pg.mkPen("w", width=2, style=Qt.PenStyle.DashLine), brush=pg.mkBrush(None))
        for scatter in (self._unprocessed, self._processed, self._current, self._selected):
            self.addItem(scatter)
        self._unprocessed.sigClicked.connect(self._on_clicked)
        self._processed.sigClicked.connect(self._on_clicked)

    def set_dataset(self, dataset: Optional[Dataset]) -> None:
        self._dataset = dataset
        self._fit_range()
        self._redraw()

    def set_axes(self, ax: int, ay: int) -> None:
        self._ax, self._ay = ax, ay
        self._fit_range()
        self._redraw()

    def update_view(self, view: ExecutionView) -> None:
        self._view = view
        self._redraw()

    def _axes(self):
        d = self._dataset.n_dims
        return min(self._ax, d - 1), min(self._ay, d - 1)

    def _coords(self):
        ds = self._dataset
        ax, ay = self._axes()
        xs = ds.data[:, ax]
        ys = ds.data[:, ay] if ds.n_dims > 1 else np.zeros(ds.n_samples)
        return xs, ys

    def _fit_range(self) -> None:
        if self._dataset is None:
            return
        xs, ys = self._coords()
        ax, ay = self._axes()
        self.setLabel("bottom", f"x{ax + 1}")
        self.setLabel("left", f"x{ay + 1}" if self._dataset.n_dims > 1 else "")
        pad = 0.05
        x_lo, x_hi = float(xs.min()), float(xs.max())
        y_lo, y_hi = float(ys.min()), float(ys.max())
        if self._dataset.is_unit_range():
            x_lo, x_hi, y_lo, y_hi = 0.0, 1.0, 0.0, 1.0
        self.setXRange(x_lo - pad, x_hi + pad, padding=0)
        self.setYRange(y_lo - pad, y_hi + pad, padding=0)

    def _brush(self, category_id: int):
        brush = self._brushes.get(category_id)
        if brush is None:
            brush = pg.mkBrush(category_color(category_id))
            self._brushes[category_id] = brush
        return brush

    def _clear_boxes(self) -> None:
        for curve in self._boxes:
            self.removeItem(curve)
        self._boxes.clear()

    def _redraw(self) -> None:
        ds, view = self._dataset, self._view
        self._clear_boxes()
        if ds is None:
            for s in (self._unprocessed, self._processed, self._current, self._selected):
                s.setData(x=[], y=[])
            return

        n, d = ds.n_samples, ds.n_dims
        xs, ys = self._coords()
        ax, ay = self._axes()

        assigned = np.zeros(n, dtype=bool)
        ids = np.full(n, -1, dtype=int)
        if view is not None and view.assignments:
            keys = np.fromiter(view.assignments.keys(), dtype=int, count=len(view.assignments))
            vals = np.fromiter(view.assignments.values(), dtype=int, count=len(view.assignments))
            ok = keys < n
            assigned[keys[ok]] = True
            ids[keys[ok]] = vals[ok]

        un = np.flatnonzero(~assigned)
        pr = np.flatnonzero(assigned)
        if len(un):
            self._unprocessed.setData(x=xs[un], y=ys[un], data=un)
        else:
            self._unprocessed.setData(x=[], y=[])
        if len(pr):
            brushes = [self._brush(int(c)) for c in ids[pr]]
            self._processed.setData(x=xs[pr], y=ys[pr], brush=brushes, data=pr)
        else:
            self._processed.setData(x=[], y=[])

        cur = view.current_input if view else None
        if cur is not None and 0 <= cur < n:
            self._current.setData(x=[xs[cur]], y=[ys[cur]])
        else:
            self._current.setData(x=[], y=[])

        sel = view.selected_sample if view else None
        if sel is not None and 0 <= sel < n:
            self._selected.setData(x=[xs[sel]], y=[ys[sel]])
        else:
            self._selected.setData(x=[], y=[])

        if view is not None and view.complement_coded:
            for cat in view.categories:
                if len(cat.weight) != 2 * d:
                    continue
                lo = cat.weight[:d]
                hi = 1.0 - cat.weight[d:]
                x0, x1 = lo[ax], hi[ax]
                y0, y1 = (lo[ay], hi[ay]) if d > 1 else (-0.02, 0.02)
                width = 3 if cat.id == view.selected_category else 1.5
                curve = pg.PlotCurveItem(
                    x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0],
                    pen=pg.mkPen(category_color(cat.id), width=width),
                )
                self.addItem(curve)
                self._boxes.append(curve)

    def _on_clicked(self, *args) -> None:
        points = next((a for a in args if isinstance(a, (list, tuple, np.ndarray))), None)
        if points is None or len(points) == 0:
            return
        data = points[0].data()
        if data is not None:
            self.sample_clicked.emit(int(data))
