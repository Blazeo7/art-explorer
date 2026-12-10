from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont
from PyQt6.QtWidgets import QAbstractItemView, QTreeWidget, QTreeWidgetItem

from art.execution.events import Event
from gui.algorithms.base import AlgorithmAdapter
from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel
from gui.models import class_name, cluster_name
from gui.visualization.palette import category_hex, qcolor, theme

_NO_BG = QBrush()
_ROLE_STEP = Qt.ItemDataRole.UserRole
_ROLE_INPUT = Qt.ItemDataRole.UserRole + 1


class EventLogPanel(BasePanel):
    """Every recorded step, grouped by point.

    Clicking a step jumps there; clicking a point selects it. Steps after the
    current position (recorded, but not "happened yet") are dimmed.
    """

    step_requested = pyqtSignal(int)
    sample_requested = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__("Event log", parent)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["Step", "What happened"])
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tree.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tree.header().setStretchLastSection(True)
        self.tree.setColumnWidth(0, 92)
        self.body.addWidget(self.tree, 1)

        self._events: Tuple[Event, ...] = ()
        self._items: List[QTreeWidgetItem] = []  # index = step - 1
        self._headers: Dict[int, QTreeWidgetItem] = {}
        self._clusters: Dict[int, int] = {}  # category id → cluster, from CATEGORY_CREATED events
        self._classes: Dict[int, int] = {}  # category id → class (supervised), from CATEGORY_CREATED events
        self._adapter: Optional[AlgorithmAdapter] = None
        self._dataset = None
        self._position = 0
        self._current_item: Optional[QTreeWidgetItem] = None
        self._expanded_header: Optional[QTreeWidgetItem] = None

        self.tree.itemClicked.connect(self._on_clicked)

    def apply_theme(self) -> None:
        """Rebuild the tree on the next update so every row takes the active theme's colours."""
        self._adapter = None

    def update_view(self, view: ExecutionView) -> None:
        events = view.events
        rebuild = (
            view.algorithm is not self._adapter
            or view.dataset.uid != getattr(self._dataset, "uid", None)
            or len(events) < len(self._events)
            or (self._events and events[len(self._events) - 1] is not self._events[-1])
        )
        self._adapter = view.algorithm
        self._dataset = view.dataset
        if rebuild:
            self.tree.clear()
            self._items.clear()
            self._headers.clear()
            self._clusters.clear()
            self._classes.clear()
            self._events = ()
            self._current_item = None
            self._expanded_header = None
            self._position = 0
        if len(events) > len(self._events):
            self.tree.setUpdatesEnabled(False)
            for event in events[len(self._events):]:
                self._append(event)
            self.tree.setUpdatesEnabled(True)
        self._events = events
        self._move_to(view.position, force=rebuild)

    # ------------------------------------------------------------- internals

    def _header(self, input_index: int) -> QTreeWidgetItem:
        header = self._headers.get(input_index)
        if header is None:
            header = QTreeWidgetItem(self.tree)
            header.setData(0, _ROLE_INPUT, input_index)
            header.setText(0, f"Point #{input_index + 1}")
            font = header.font(0)
            font.setBold(True)
            header.setFont(0, font)
            header.setFont(1, font)
            self._headers[input_index] = header
            self._set_header_text(header, input_index, None)
        return header

    def _set_header_text(self, header: QTreeWidgetItem, input_index: int, category: Optional[int]) -> None:
        ds = self._dataset
        coords = ""
        if ds is not None and 0 <= input_index < ds.n_samples:
            coords = "(" + ", ".join(f"{v:.2f}" for v in ds.data[input_index][:4]) + ")"
        if category is None:
            header.setText(1, f"{coords}  …")
            header.setForeground(1, QBrush(QColor(theme().log_text)))
        else:
            cluster, label = self._clusters.get(category), self._classes.get(category)
            if cluster is not None:
                name, color = f"C{category} (cluster {cluster_name(cluster)})", cluster
            elif label is not None:
                name, color = f"C{category} ({class_name(label)})", label
            else:
                name, color = f"C{category}", category
            header.setText(1, f"{coords}  →  {name}")
            header.setForeground(1, QBrush(QColor(category_hex(color))))

    def _append(self, event: Event) -> None:
        adapter = self._adapter
        header = self._header(event.input_index)
        item = QTreeWidgetItem(header)
        item.setData(0, _ROLE_STEP, event.step)
        item.setText(0, f"{event.step}")
        item.setTextAlignment(0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        item.setText(1, adapter.describe_event(event))
        item.setToolTip(1, adapter.event_details(event))
        tones = theme().tones
        item.setForeground(1, QBrush(QColor(tones.get(adapter.event_tone(event), tones["neutral"]))))
        item.setForeground(0, QBrush(QColor(theme().muted)))
        self._items.append(item)
        if event.type_name == "CATEGORY_CREATED" and event.data.get("cluster") is not None:
            self._clusters[event.category_id] = int(event.data["cluster"])
        if event.type_name == "CATEGORY_CREATED" and event.data.get("label") is not None and adapter.supervised:
            self._classes[event.category_id] = int(event.data["label"])
        category = adapter.assignment(event)
        if category is not None:
            self._set_header_text(header, event.input_index, category)

    def _style(self, item: QTreeWidgetItem, future: bool) -> None:
        step = item.data(0, _ROLE_STEP)
        event = self._events[step - 1] if 0 < step <= len(self._events) else None
        t = theme()
        if future:
            color = QColor(t.log_future)
        elif event is not None:
            color = QColor(t.tones.get(self._adapter.event_tone(event), t.neutral_tone))
        else:
            color = QColor(t.log_text)
        item.setForeground(1, QBrush(color))

    def _move_to(self, position: int, force: bool = False) -> None:
        old = self._position
        if force:
            for i, item in enumerate(self._items):
                self._style(item, i + 1 > position)
        else:
            lo, hi = sorted((old, position))
            for i in range(lo, min(hi, len(self._items))):
                self._style(self._items[i], i + 1 > position)
        self._position = position

        if self._current_item is not None:
            for col in (0, 1):
                self._current_item.setBackground(col, _NO_BG)
            font = self._current_item.font(1)
            font.setBold(False)
            self._current_item.setFont(1, font)
            self._current_item = None
        if 0 < position <= len(self._items):
            item = self._items[position - 1]
            for col in (0, 1):
                item.setBackground(col, QBrush(qcolor(theme().log_current_bg)))
            font = QFont(item.font(1))
            font.setBold(True)
            item.setFont(1, font)
            self._current_item = item
            header = item.parent()
            if header is not self._expanded_header:
                if self._expanded_header is not None:
                    self._expanded_header.setExpanded(False)
                header.setExpanded(True)
                self._expanded_header = header
            self.tree.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)

    def _on_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        step = item.data(0, _ROLE_STEP)
        if step is not None:
            self.step_requested.emit(int(step))
            return
        index = item.data(0, _ROLE_INPUT)
        if index is not None:
            self.sample_requested.emit(int(index))
