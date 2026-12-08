from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QToolButton, QVBoxLayout, QWidget

from gui.models import ExecutionView
from gui.visualization.palette import status_style
from gui.widgets.icons import set_icon

BASE_DELAY = 880  # ms between animated steps at ×1
SPEEDS = (1, 2, 4, 8, 16)
DEFAULT_SPEED = 4


def speed_delay(multiplier: int) -> int:
    return round(BASE_DELAY / multiplier)


def tool_button(icon_name: str, tooltip: str, role: str = "default", size: int = 22) -> QToolButton:
    """Flat icon button; `role` picks the icon colour from the active theme."""
    button = QToolButton()
    set_icon(button, icon_name, role)
    button.setIconSize(QSize(size, size))
    button.setToolTip(tooltip)
    button.setAutoRaise(True)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


def _repolish(widget: QWidget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class ExecutionBar(QWidget):
    """Simulation controls: transport buttons, speed chips, progress and status."""

    play_clicked = pyqtSignal()
    step_clicked = pyqtSignal()
    back_clicked = pyqtSignal()
    to_end_clicked = pyqtSignal()
    to_start_clicked = pyqtSignal()
    delay_changed = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        outer.addLayout(row)

        self.to_start_btn = tool_button("to_start", "Back to the start (Home)\nThe recorded steps are kept")
        self.back_btn = tool_button("step_back", "Step back (←)")
        self.play_btn = tool_button("play", "Play (Space)", "on_accent", 18)
        self.play_btn.setObjectName("PlayButton")
        self.play_btn.setAutoRaise(False)
        self.play_btn.setFixedSize(36, 36)
        self.play_btn.setProperty("playing", False)
        self.step_btn = tool_button("step_forward", "Step forward (→)\nOne stage of the algorithm")
        self.end_btn = tool_button("to_end", "Run to the end (End)")
        for button in (self.to_start_btn, self.back_btn):
            row.addWidget(button)
        row.addSpacing(4)
        row.addWidget(self.play_btn)
        row.addSpacing(4)
        for button in (self.step_btn, self.end_btn):
            row.addWidget(button)

        row.addSpacing(14)
        speed_box = QWidget()
        speed_box.setObjectName("Segmented")
        speed_row = QHBoxLayout(speed_box)
        speed_row.setContentsMargins(3, 3, 3, 3)
        speed_row.setSpacing(2)
        self.speed_buttons = {}
        for multiplier in SPEEDS:
            button = QToolButton()
            button.setObjectName("Segment")
            button.setText(f"×{multiplier}")
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setToolTip(f"Animation speed ×{multiplier} ({speed_delay(multiplier)} ms per step)")
            button.clicked.connect(lambda _c=False, m=multiplier: self._set_speed(m))
            speed_row.addWidget(button)
            self.speed_buttons[multiplier] = button
        self.speed_buttons[DEFAULT_SPEED].setChecked(True)
        self._speed = DEFAULT_SPEED
        row.addWidget(speed_box)

        row.addStretch(1)
        self.progress = QLabel("")
        self.progress.setObjectName("Muted")
        row.addWidget(self.progress)
        row.addSpacing(10)
        self.status = QLabel("")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status.setMinimumWidth(92)
        row.addWidget(self.status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("SlimProgress")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(3)
        outer.addWidget(self.progress_bar)

        self._playing = False
        self.play_btn.clicked.connect(self.play_clicked)
        self.step_btn.clicked.connect(self.step_clicked)
        self.back_btn.clicked.connect(self.back_clicked)
        self.end_btn.clicked.connect(self.to_end_clicked)
        self.to_start_btn.clicked.connect(self.to_start_clicked)

    @property
    def speed(self) -> int:
        return self._speed

    @property
    def delay(self) -> int:
        return speed_delay(self._speed)

    def _set_speed(self, multiplier: int) -> None:
        self._speed = multiplier
        self.speed_buttons[multiplier].setChecked(True)
        self.delay_changed.emit(self.delay)

    def update_view(self, view: ExecutionView) -> None:
        if view.running != self._playing:
            self._playing = view.running
            set_icon(self.play_btn, "pause" if view.running else "play", "on_accent")
            self.play_btn.setToolTip("Pause (Space)" if view.running else "Play (Space)")
            self.play_btn.setProperty("playing", view.running)
            _repolish(self.play_btn)
        self.play_btn.setEnabled(view.can_play)
        self.step_btn.setEnabled(view.can_step)
        self.end_btn.setEnabled(view.can_step)
        self.back_btn.setEnabled(view.can_back)
        self.to_start_btn.setEnabled(view.can_reset)

        bg, fg, label = status_style(view.status)
        self.status.setText(label)
        self.status.setStyleSheet(
            f"background:{bg}; color:{fg}; border-radius:11px; padding:4px 12px; font-weight:600;"
        )
        self.progress.setText(
            f"step <b>{view.position}</b> &nbsp;·&nbsp; <b>{view.processed}</b> / {view.n_inputs} points"
        )
        self.progress_bar.setRange(0, max(view.n_inputs, 1))
        self.progress_bar.setValue(view.processed)
