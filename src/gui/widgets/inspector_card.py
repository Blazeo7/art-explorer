from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from gui.inspection import CategorySummary, PointSummary
from gui.widgets.icons import set_icon


class InspectorCard(QFrame):
    """Compact card floating in the plot's corner: the essentials of the inspected point or category."""

    decision_requested = pyqtSignal(int)   # point index
    replay_requested = pyqtSignal(int)     # point index
    creation_requested = pyqtSignal(int)   # category id
    decide_now_requested = pyqtSignal(int)  # point index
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
        buttons.setSpacing(6)
        buttons.addStretch(1)
        self.replay_btn = self._action_button("to_start", "accent")
        self.replay_btn.setToolTip("<b>Replay decision</b><br>Go to just before this point was presented, "
                                   "then step through its search")
        self.decide_btn = self._action_button("bolt", "pause")
        self.decide_btn.setToolTip("<b>Decide now</b><br>Present this point next, ahead of the waiting ones, "
                                   "and jump to its decision")
        self.action_btn = self._action_button("target", "play")
        for button in (self.replay_btn, self.decide_btn, self.action_btn):
            buttons.addWidget(button)
        layout.addLayout(buttons)

        self.setFixedWidth(280)
        self.close_btn.clicked.connect(self.close_requested)
        self.replay_btn.clicked.connect(lambda: self._point is not None and self.replay_requested.emit(self._point))
        self.decide_btn.clicked.connect(
            lambda: self._point is not None and self.decide_now_requested.emit(self._point))
        self.action_btn.clicked.connect(self._on_action)

    @staticmethod
    def _action_button(icon_name: str, role: str) -> QToolButton:
        button = QToolButton()
        button.setObjectName("CardAction")
        set_icon(button, icon_name, role)
        button.setIconSize(QSize(18, 18))
        button.setFixedSize(34, 30)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    # ------------------------------------------------------------------ API

    def set_point(self, summary: PointSummary) -> None:
        self._point, self._category = summary.index, None
        self.title.setText(summary.title_html)
        self._set_rows((*summary.class_rows, ("Category", summary.category_html), ("Match", summary.match_text),
                        ("Status", summary.status_html)))
        self.replay_btn.setVisible(True)
        self.replay_btn.setEnabled(summary.can_replay)
        self.decide_btn.setVisible(True)
        self.decide_btn.setEnabled(summary.can_decide_now)
        decided = summary.decision_label == "Show decision"
        self._set_action("target" if decided else "to_end", summary.decision_label, summary.decision_tooltip,
                         summary.can_decide)

    def set_category(self, summary: CategorySummary) -> None:
        self._point, self._category = None, summary.category_id
        self.title.setText(summary.title_html)
        self._set_rows(summary.rows)
        self.replay_btn.setVisible(False)
        self.decide_btn.setVisible(False)
        tooltip = (f"Jump to step {summary.created_step}, where this category was created"
                   if summary.created_step is not None else "")
        self._set_action("sparkle", "Show creation", tooltip, summary.can_show_creation)

    # ------------------------------------------------------------- internals

    def _set_action(self, icon_name: str, title: str, tooltip: str, enabled: bool) -> None:
        set_icon(self.action_btn, icon_name, "play")
        self.action_btn.setToolTip(f"<b>{title}</b><br>{tooltip}" if tooltip else f"<b>{title}</b>")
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
