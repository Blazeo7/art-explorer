from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QSlider, QToolButton, QWidget

from gui.models import ExecutionView
from gui.visualization.palette import status_style
from gui.widgets.icons import set_icon

# Delay between animated steps (ms), slowest → fastest. 0 = as fast as possible.
SPEED_DELAYS = (1200, 700, 400, 220, 120, 50, 0)
DEFAULT_SPEED = 3


def tool_button(icon_name: str, tooltip: str, role: str = "default", size: int = 22) -> QToolButton:
    """Flat icon button; `role` picks the icon colour from the active theme."""
    button = QToolButton()
    set_icon(button, icon_name, role)
    button.setIconSize(QSize(size, size))
    button.setToolTip(tooltip)
    button.setAutoRaise(True)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return button


class ExecutionBar(QWidget):
    """Compact simulation controls: transport buttons, speed, status and progress."""

    play_clicked = pyqtSignal()
    step_clicked = pyqtSignal()
    back_clicked = pyqtSignal()
    to_end_clicked = pyqtSignal()
    to_start_clicked = pyqtSignal()
    delay_changed = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)

        self.to_start_btn = tool_button("to_start", "Back to the start (Home)\nThe recorded steps are kept")
        self.back_btn = tool_button("step_back", "Step back (←)")
        self.play_btn = tool_button("play", "Play (Space)", "play", 26)
        self.step_btn = tool_button("step_forward", "Step forward (→)\nOne stage of the algorithm")
        self.end_btn = tool_button("to_end", "Run to the end (End)")
        for button in (self.to_start_btn, self.back_btn, self.play_btn, self.step_btn, self.end_btn):
            row.addWidget(button)

        row.addSpacing(10)
        speed_label = QLabel("Speed")
        speed_label.setObjectName("Muted")
        row.addWidget(speed_label)
        self.speed = QSlider(Qt.Orientation.Horizontal)
        self.speed.setRange(0, len(SPEED_DELAYS) - 1)
        self.speed.setValue(DEFAULT_SPEED)
        self.speed.setFixedWidth(90)
        self.speed.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed.setToolTip("Animation speed")
        row.addWidget(self.speed)

        row.addStretch(1)
        self.progress = QLabel("")
        self.progress.setObjectName("Muted")
        row.addWidget(self.progress)
        row.addSpacing(8)
        self.status = QLabel("")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status.setMinimumWidth(84)
        row.addWidget(self.status)

        self._playing = False
        self.play_btn.clicked.connect(self.play_clicked)
        self.step_btn.clicked.connect(self.step_clicked)
        self.back_btn.clicked.connect(self.back_clicked)
        self.end_btn.clicked.connect(self.to_end_clicked)
        self.to_start_btn.clicked.connect(self.to_start_clicked)
        self.speed.valueChanged.connect(lambda v: self.delay_changed.emit(SPEED_DELAYS[v]))

    @property
    def delay(self) -> int:
        return SPEED_DELAYS[self.speed.value()]

    def update_view(self, view: ExecutionView) -> None:
        if view.running != self._playing:
            self._playing = view.running
            if view.running:
                set_icon(self.play_btn, "pause", "pause")
                self.play_btn.setToolTip("Pause (Space)")
            else:
                set_icon(self.play_btn, "play", "play")
                self.play_btn.setToolTip("Play (Space)")
        self.play_btn.setEnabled(view.can_play)
        self.step_btn.setEnabled(view.can_step)
        self.end_btn.setEnabled(view.can_step)
        self.back_btn.setEnabled(view.can_back)
        self.to_start_btn.setEnabled(view.can_reset)

        bg, fg, label = status_style(view.status)
        self.status.setText(label)
        self.status.setStyleSheet(
            f"background:{bg}; color:{fg}; border-radius:10px; padding:3px 10px; font-weight:600;"
        )
        self.progress.setText(
            f"Step <b>{view.position}</b> · processed <b>{view.processed}</b> / {view.n_inputs} points"
        )
