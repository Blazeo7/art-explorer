from __future__ import annotations

from typing import Optional, Sequence

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from gui.algorithms.base import PhaseSpec
from gui.visualization.palette import theme


class PhaseStrip(QWidget):
    """Row of chips naming the algorithm's stages; the stage that just ran is lit."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._phases: Sequence[PhaseSpec] = ()
        self._current: Optional[str] = None
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(320, 30)

    def minimumSizeHint(self) -> QSize:
        return QSize(160, 30)

    def set_phases(self, phases: Sequence[PhaseSpec]) -> None:
        if tuple(phases) != tuple(self._phases):
            self._phases = tuple(phases)
            self.update()

    def set_current(self, key: Optional[str]) -> None:
        if key != self._current:
            self._current = key
            self.update()

    def _chip_rects(self):
        n = len(self._phases)
        if n == 0:
            return []
        gap = 9.0
        width = (self.width() - gap * (n - 1)) / n
        return [QRectF(i * (width + gap), 2, width, self.height() - 4) for i in range(n)]

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1.5))
        painter.setFont(font)
        metrics = QFontMetrics(font)
        rects = self._chip_rects()
        t = theme()
        for i, (phase, rect) in enumerate(zip(self._phases, rects)):
            lit = phase.key == self._current
            tone = QColor(t.states.get(phase.tone, t.states["active"]))
            if lit:
                bg = QColor(tone)
                bg.setAlpha(t.phase_lit_alpha)
                painter.setPen(QPen(tone, 1.4))
                painter.setBrush(bg)
            else:
                painter.setPen(QPen(QColor(t.phase_idle_border), 1))
                painter.setBrush(QColor(t.phase_idle_bg))
            painter.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
            painter.setPen(tone if lit else QColor(t.phase_idle_fg))
            text = metrics.elidedText(phase.label, Qt.TextElideMode.ElideRight, int(rect.width() - 4))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
            if i < len(rects) - 1:
                x = rect.right() + 2.5
                y = rect.center().y()
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(t.phase_arrow))
                painter.drawPolygon(QPolygonF([QPointF(x, y - 3.5), QPointF(x + 4.5, y), QPointF(x, y + 3.5)]))
        painter.end()

    def mouseMoveEvent(self, event) -> None:
        for phase, rect in zip(self._phases, self._chip_rects()):
            if rect.contains(event.position()):
                self.setToolTip(f"<b>{phase.label}</b><br>{phase.hint}")
                return
        self.setToolTip("")
