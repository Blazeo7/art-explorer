from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout, QWidget

from gui.inspection import CategorySummary, PointSummary
from gui.widgets.icons import set_icon


class InspectorCard(QFrame):
    """Compact card floating in the plot's corner: the essentials of the inspected point or category."""

    decision_requested = pyqtSignal(int)   # point index
    replay_requested = pyqtSignal(int)     # point index
    creation_requested = pyqtSignal(int)   # category id
    close_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("InspectorCard")
        self._point: Optional[int] = None
        self._category: Optional[int] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 8, 8)
        layout.setSpacing(4)

        top = QHBoxLayout()
        self.title = QLabel("")
        self.title.setObjectName("SampleTitle")
        top.addWidget(self.title, 1)
        self.close_btn = QToolButton()
        set_icon(self.close_btn, "close", "close")
        self.close_btn.setIconSize(QSize(14, 14))
        self.close_btn.setAutoRaise(True)
        self.close_btn.setToolTip("Deselect")
        self.close_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        top.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)

        self._rows_host = QWidget()
        self._grid = QGridLayout(self._rows_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(2)
        self._grid.setColumnStretch(1, 1)
        self._row_labels: List[Tuple[QLabel, QLabel]] = []
        layout.addWidget(self._rows_host)

        buttons = QHBoxLayout()
        buttons.setSpacing(4)
        self.replay_btn = QToolButton()
        set_icon(self.replay_btn, "to_start", "accent")
        self.replay_btn.setIconSize(QSize(16, 16))
        self.replay_btn.setToolTip("Replay decision: go to just before this point was presented")
        self.replay_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.action_btn = QPushButton("")
        set_icon(self.action_btn, "step_forward", "play")
        self.action_btn.setIconSize(QSize(14, 14))
        self.action_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        buttons.addWidget(self.replay_btn)
        buttons.addWidget(self.action_btn, 1)
        layout.addLayout(buttons)

        self.setFixedWidth(280)
        self.close_btn.clicked.connect(self.close_requested)
        self.replay_btn.clicked.connect(lambda: self._point is not None and self.replay_requested.emit(self._point))
        self.action_btn.clicked.connect(self._on_action)

    # ------------------------------------------------------------------ API

    def set_point(self, summary: PointSummary) -> None:
        self._point, self._category = summary.index, None
        self.title.setText(summary.title_html)
        self._set_rows((("Category", summary.category_html), ("Match", summary.match_text),
                        ("Status", summary.status_html)))
        self.replay_btn.setVisible(True)
        self.replay_btn.setEnabled(summary.can_replay)
        self._set_action(summary.decision_label, summary.decision_tooltip, summary.can_decide)

    def set_category(self, summary: CategorySummary) -> None:
        self._point, self._category = None, summary.category_id
        self.title.setText(summary.title_html)
        self._set_rows(summary.rows)
        self.replay_btn.setVisible(False)
        tooltip = (f"Jump to step {summary.created_step}, where this category was created"
                   if summary.created_step is not None else "")
        self._set_action("Show creation", tooltip, summary.can_show_creation)

    # ------------------------------------------------------------- internals

    def _set_action(self, text: str, tooltip: str, enabled: bool) -> None:
        self.action_btn.setText(text)
        self.action_btn.setToolTip(tooltip)
        self.action_btn.setEnabled(enabled)

    def _set_rows(self, rows: Sequence[Tuple[str, str]]) -> None:
        while len(self._row_labels) < len(rows):
            caption, value = QLabel(), QLabel()
            caption.setObjectName("Muted")
            value.setWordWrap(True)
            row = len(self._row_labels)
            self._grid.addWidget(caption, row, 0, Qt.AlignmentFlag.AlignTop)
            self._grid.addWidget(value, row, 1)
            self._row_labels.append((caption, value))
        for i, (caption, value) in enumerate(self._row_labels):
            visible = i < len(rows)
            caption.setVisible(visible)
            value.setVisible(visible)
            if visible:
                caption.setText(rows[i][0])
                value.setText(rows[i][1])
        self.adjustSize()

    def _on_action(self) -> None:
        if self._point is not None:
            self.decision_requested.emit(self._point)
        elif self._category is not None:
            self.creation_requested.emit(self._category)
