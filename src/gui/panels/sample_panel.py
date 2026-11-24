from __future__ import annotations

from html import escape
from typing import Optional

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFormLayout, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea

from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel
from gui.point_summary import summarize_point
from gui.visualization.palette import TONE_COLORS
from gui.widgets.icons import icon


class SamplePanel(BasePanel):
    """Explains how the selected point was classified and links to the relevant steps."""

    replay_requested = pyqtSignal(int)
    decision_requested = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__("Selected point", parent)
        self._index: Optional[int] = None

        self.placeholder = QLabel("Click a point on the plot (or a point in the event log) to see "
                                  "how the network classified it.")
        self.placeholder.setObjectName("Hint")
        self.placeholder.setWordWrap(True)
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.body.addWidget(self.placeholder, 1)

        self.title = QLabel("")
        self.title.setObjectName("SampleTitle")
        self.body.addWidget(self.title)

        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(3)
        self.category_label = QLabel("–")
        self.match_label = QLabel("–")
        self.status_label = QLabel("–")
        self.status_label.setWordWrap(True)
        form.addRow("Category", self.category_label)
        form.addRow("Match value", self.match_label)
        form.addRow("Status", self.status_label)
        self.form_host = form
        self.body.addLayout(form)

        self.story = QLabel("")
        self.story.setWordWrap(True)
        self.story.setTextFormat(Qt.TextFormat.RichText)
        self.story.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.story_scroll = QScrollArea()
        self.story_scroll.setWidget(self.story)
        self.story_scroll.setWidgetResizable(True)
        self.story_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.story_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.story_scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        self.body.addWidget(self.story_scroll, 1)

        buttons = QHBoxLayout()
        self.replay_btn = QPushButton(icon("to_start", "#8ab4f8"), "Replay decision")
        self.replay_btn.setToolTip(
            "Go to the moment just before this point was presented,\nthen use Step (→) to follow the decision"
        )
        self.decision_btn = QPushButton(icon("step_forward", "#3ddc84"), "Show decision")
        for button in (self.replay_btn, self.decision_btn):
            button.setIconSize(QSize(16, 16))
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            buttons.addWidget(button)
        buttons.addStretch(1)
        self.body.addLayout(buttons)

        self.replay_btn.clicked.connect(lambda: self._index is not None and self.replay_requested.emit(self._index))
        self.decision_btn.clicked.connect(lambda: self._index is not None and self.decision_requested.emit(self._index))
        self._show_details(False)

    def _show_details(self, visible: bool) -> None:
        self.placeholder.setVisible(not visible)
        for widget in (self.title, self.story_scroll, self.replay_btn, self.decision_btn):
            widget.setVisible(visible)
        for row in range(self.form_host.rowCount()):
            self.form_host.setRowVisible(row, visible)

    def update_view(self, view: ExecutionView) -> None:
        summary = summarize_point(view)
        if summary is None:
            self._index = None
            self._show_details(False)
            return
        self._index = summary.index
        self._show_details(True)
        self.title.setText(summary.title_html)
        self.category_label.setText(summary.category_html)
        self.match_label.setText(summary.match_text)
        self.status_label.setText(summary.status_html)

        lines = view.algorithm.decision_story(view.selected_events)
        if lines:
            rows = "".join(
                f"<tr><td style='color:#6a6a6a; padding-right:8px' align='right'>{line.step or ''}</td>"
                f"<td style='color:{TONE_COLORS.get(line.tone, TONE_COLORS['neutral'])}'>{escape(line.text)}</td></tr>"
                for line in lines
            )
            self.story.setText(f"<table cellspacing='0' cellpadding='1'>{rows}</table>")
        else:
            self.story.setText("")

        self.replay_btn.setEnabled(summary.can_replay)
        self.decision_btn.setText(summary.decision_label)
        self.decision_btn.setToolTip(summary.decision_tooltip)
        self.decision_btn.setEnabled(summary.can_decide)
