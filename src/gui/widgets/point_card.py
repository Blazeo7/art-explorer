from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout

from gui.point_summary import PointSummary
from gui.widgets.icons import icon


class PointCard(QFrame):
    """Compact card with the essentials of the selected point, floating over the plot.

    Shown in the enlarged plot mode, where the event log and point panel are hidden.
    """

    decision_requested = pyqtSignal(int)
    replay_requested = pyqtSignal(int)
    close_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("PointCard")
        self._index: Optional[int] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 8, 8)
        layout.setSpacing(4)

        top = QHBoxLayout()
        self.title = QLabel("")
        self.title.setObjectName("SampleTitle")
        top.addWidget(self.title, 1)
        self.close_btn = QToolButton()
        self.close_btn.setIcon(icon("close", "#9a9a9a"))
        self.close_btn.setIconSize(QSize(14, 14))
        self.close_btn.setAutoRaise(True)
        self.close_btn.setToolTip("Deselect")
        self.close_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        top.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(top)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        self.category_label = QLabel("–")
        self.match_label = QLabel("–")
        self.status_label = QLabel("–")
        self.status_label.setWordWrap(True)
        for row, (name, value) in enumerate((("Category", self.category_label), ("Match", self.match_label),
                                             ("Status", self.status_label))):
            caption = QLabel(name)
            caption.setObjectName("Muted")
            grid.addWidget(caption, row, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(value, row, 1)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)

        buttons = QHBoxLayout()
        buttons.setSpacing(4)
        self.replay_btn = QToolButton()
        self.replay_btn.setIcon(icon("to_start", "#8ab4f8"))
        self.replay_btn.setIconSize(QSize(16, 16))
        self.replay_btn.setToolTip("Replay decision: go to just before this point was presented")
        self.replay_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.decision_btn = QPushButton(icon("step_forward", "#3ddc84"), "Show decision")
        self.decision_btn.setIconSize(QSize(14, 14))
        self.decision_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        buttons.addWidget(self.replay_btn)
        buttons.addWidget(self.decision_btn, 1)
        layout.addLayout(buttons)

        self.setFixedWidth(270)
        self.close_btn.clicked.connect(self.close_requested)
        self.replay_btn.clicked.connect(lambda: self._index is not None and self.replay_requested.emit(self._index))
        self.decision_btn.clicked.connect(lambda: self._index is not None and self.decision_requested.emit(self._index))

    def set_summary(self, summary: Optional[PointSummary]) -> None:
        if summary is None:
            self._index = None
            return
        self._index = summary.index
        self.title.setText(summary.title_html)
        self.category_label.setText(summary.category_html)
        self.match_label.setText(summary.match_text)
        self.status_label.setText(summary.status_html)
        self.replay_btn.setEnabled(summary.can_replay)
        self.decision_btn.setText(summary.decision_label)
        self.decision_btn.setToolTip(summary.decision_tooltip)
        self.decision_btn.setEnabled(summary.can_decide)
        self.adjustSize()
