"""Small custom controls: an animated toggle switch and a segmented control."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from PyQt6.QtCore import QEasingCurve, QRectF, QSize, Qt, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QAbstractButton, QButtonGroup, QHBoxLayout, QSizePolicy, QToolButton, QWidget

from gui.visualization.palette import theme
from gui.widgets.icons import set_icon


class ToggleSwitch(QAbstractButton):
    """iOS-style on/off switch painted in the active theme; the knob slides when toggled."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._offset = 0.0  # 0 = off, 1 = on
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(140)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self._set_offset)
        self.toggled.connect(self._animate)

    def sizeHint(self) -> QSize:
        return QSize(36, 20)

    def setChecked(self, checked: bool) -> None:  # noqa: N802 (Qt API)
        """Programmatic changes jump without animation."""
        super().setChecked(checked)
        self._animation.stop()
        self._set_offset(1.0 if checked else 0.0)

    def _animate(self, checked: bool) -> None:
        self._animation.stop()
        self._animation.setStartValue(self._offset)
        self._animation.setEndValue(1.0 if checked else 0.0)
        self._animation.start()

    def _set_offset(self, value) -> None:
        self._offset = float(value)
        self.update()

    def paintEvent(self, _event) -> None:
        t = theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        radius = rect.height() / 2
        off, on = QColor(t.track), QColor(t.accent)
        track = QColor(
            round(off.red() + (on.red() - off.red()) * self._offset),
            round(off.green() + (on.green() - off.green()) * self._offset),
            round(off.blue() + (on.blue() - off.blue()) * self._offset),
        )
        if not self.isEnabled():
            track.setAlpha(110)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(rect, radius, radius)
        knob = rect.height() - 4
        x = rect.left() + 2 + (rect.width() - knob - 4) * self._offset
        p.setBrush(QColor(t.handle))
        p.drawEllipse(QRectF(x, rect.top() + 2, knob, knob))


class SegmentedControl(QWidget):
    """Row of exclusive, joined buttons (tabs). Emits the key of the newly chosen segment."""

    changed = pyqtSignal(str)

    def __init__(self, segments: Sequence[Tuple[str, str, Optional[str], str]], icon_size: int = 16,
                 parent=None) -> None:
        """`segments`: (key, text, icon name or None, tooltip)."""
        super().__init__(parent)
        self.setObjectName("Segmented")
        row = QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.buttons: Dict[str, QToolButton] = {}
        for key, text, icon_name, tooltip in segments:
            button = QToolButton()
            button.setObjectName("Segment")
            button.setCheckable(True)
            button.setText(text)
            button.setToolTip(tooltip)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            if icon_name:
                set_icon(button, icon_name, "accent")
                button.setIconSize(QSize(icon_size, icon_size))
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self._group.addButton(button)
            row.addWidget(button)
            self.buttons[key] = button
            button.clicked.connect(lambda _checked=False, k=key: self.changed.emit(k))

    def current(self) -> Optional[str]:
        return next((k for k, b in self.buttons.items() if b.isChecked()), None)

    def set_current(self, key: str) -> None:
        button = self.buttons.get(key)
        if button is not None and not button.isChecked():
            button.setChecked(True)
