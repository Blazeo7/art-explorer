from __future__ import annotations

from html import escape
from typing import Optional

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QFormLayout, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea

from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel
from gui.visualization.palette import TONE_COLORS, category_hex
from gui.widgets.icons import icon

_STATUS_COLORS = {
    "waiting": "#9a9a9a",
    "processing": "#ffd54a",
    "joined": "#3ddc84",
    "created": "#c98bdb",
}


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
        index = view.selected_sample
        ds = view.dataset
        if index is None or index >= ds.n_samples:
            self._index = None
            self._show_details(False)
            return
        self._index = index
        self._show_details(True)
        adapter = view.algorithm
        coords = ", ".join(f"{v:.3f}" for v in ds.data[index][:6])
        self.title.setText(f"Point #{index + 1}  <span style='color:#8a8a8a'>({coords})</span>")

        record = view.selected_record
        events = view.selected_events
        category = view.assignments.get(index)
        decided_now = category is not None

        if decided_now:
            color = category_hex(view.color_index(category))
            self.category_label.setText(f"<b style='color:{color}'>{view.category_name(category)}</b>")
        else:
            self.category_label.setText("<span style='color:#8a8a8a'>none yet</span>")

        match = adapter.match_value(events) if events else None
        self.match_label.setText(f"{match:.3f}" if match is not None else "–")

        if decided_now:
            created = any(e.type_name == "CATEGORY_CREATED" for e in events)
            key = "created" if created else "joined"
            text = f"Created new category C{category}" if created else f"Joined category C{category}"
            text += f" at step {record.end_step}"
        elif events:
            key, text = "processing", "Being processed right now"
        elif record is not None and record.end_step is not None:
            key, text = "waiting", f"Not presented yet at this step (decided at step {record.end_step})"
        else:
            key, text = "waiting", "Waiting to be presented"
        self.status_label.setText(f"<span style='color:{_STATUS_COLORS[key]}'>{text}</span>")

        lines = adapter.decision_story(events)
        if lines:
            rows = "".join(
                f"<tr><td style='color:#6a6a6a; padding-right:8px' align='right'>{line.step or ''}</td>"
                f"<td style='color:{TONE_COLORS.get(line.tone, TONE_COLORS['neutral'])}'>{escape(line.text)}</td></tr>"
                for line in lines
            )
            self.story.setText(f"<table cellspacing='0' cellpadding='1'>{rows}</table>")
        else:
            self.story.setText("")

        presented = record is not None
        self.replay_btn.setEnabled(presented)
        if record is not None and record.end_step is not None:
            self.decision_btn.setText("Show decision")
            self.decision_btn.setToolTip(f"Jump to step {record.end_step}, where its category was decided")
            self.decision_btn.setEnabled(record.end_step != view.position)
        else:
            self.decision_btn.setText("Run until decided")
            self.decision_btn.setToolTip("Run the simulation until this point gets a category")
            self.decision_btn.setEnabled(True)
