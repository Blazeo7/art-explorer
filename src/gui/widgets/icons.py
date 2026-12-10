"""Small vector icons painted with QPainter (no image assets needed)."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Callable, Dict

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QAbstractButton, QWidget

from gui.visualization.palette import theme

_Painter = Callable[[QPainter, QColor], None]


def _poly(p: QPainter, *points) -> None:
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points]))


def _stroke(p: QPainter, color: QColor, width: float = 2.2) -> None:
    pen = QPen(color, width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _fill(p: QPainter, color: QColor) -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)


def _play(p, c):
    _fill(p, c)
    _poly(p, (7, 4.5), (19.5, 12), (7, 19.5))


def _pause(p, c):
    _fill(p, c)
    p.drawRoundedRect(QRectF(6, 5, 4.2, 14), 1.2, 1.2)
    p.drawRoundedRect(QRectF(13.8, 5, 4.2, 14), 1.2, 1.2)


def _step_forward(p, c):
    _fill(p, c)
    _poly(p, (5, 5), (15, 12), (5, 19))
    p.drawRoundedRect(QRectF(16, 5, 3.2, 14), 1, 1)


def _step_back(p, c):
    _fill(p, c)
    _poly(p, (19, 5), (9, 12), (19, 19))
    p.drawRoundedRect(QRectF(4.8, 5, 3.2, 14), 1, 1)


def _to_end(p, c):
    _fill(p, c)
    _poly(p, (2.5, 5.5), (10.5, 12), (2.5, 18.5))
    _poly(p, (10.5, 5.5), (18.5, 12), (10.5, 18.5))
    p.drawRoundedRect(QRectF(18.8, 5.5, 2.8, 13), 1, 1)


def _to_start(p, c):
    _fill(p, c)
    p.drawRoundedRect(QRectF(3.5, 5.5, 2.8, 13), 1, 1)
    _poly(p, (14, 5.5), (6.5, 12), (14, 18.5))
    _poly(p, (21.5, 5.5), (14, 12), (21.5, 18.5))


def _pointer(p, c):
    _fill(p, c)
    _poly(p, (6, 3), (6, 19.5), (10.2, 15.5), (13.2, 21.5), (16, 20.2), (13.1, 14.3), (18.8, 14.3))


def _add(p, c):
    _stroke(p, c, 2)
    p.drawEllipse(QRectF(3.5, 3.5, 17, 17))
    _stroke(p, c, 2.4)
    p.drawLine(QPointF(12, 8), QPointF(12, 16))
    p.drawLine(QPointF(8, 12), QPointF(16, 12))


def _remove(p, c):
    _stroke(p, c, 2)
    p.drawEllipse(QRectF(3.5, 3.5, 17, 17))
    _stroke(p, c, 2.4)
    p.drawLine(QPointF(8.8, 8.8), QPointF(15.2, 15.2))
    p.drawLine(QPointF(15.2, 8.8), QPointF(8.8, 15.2))


def _folder(p, c):
    _fill(p, c)
    path = QPainterPath()
    path.moveTo(3, 6.5)
    path.quadTo(3, 5, 4.5, 5)
    path.lineTo(9.5, 5)
    path.lineTo(11.5, 7.2)
    path.lineTo(19.5, 7.2)
    path.quadTo(21, 7.2, 21, 8.7)
    path.lineTo(21, 17.5)
    path.quadTo(21, 19, 19.5, 19)
    path.lineTo(4.5, 19)
    path.quadTo(3, 19, 3, 17.5)
    path.closeSubpath()
    p.drawPath(path)


def _sparkle(p, c):
    _fill(p, c)

    def star(cx, cy, r, w):
        _poly(p, (cx, cy - r), (cx + w, cy - w), (cx + r, cy), (cx + w, cy + w),
              (cx, cy + r), (cx - w, cy + w), (cx - r, cy), (cx - w, cy - w))

    star(10, 13, 8, 1.8)
    star(18.5, 5.5, 3.8, 0.9)
    star(19, 18.5, 2.8, 0.7)


def _trash(p, c):
    _stroke(p, c, 2)
    p.drawLine(QPointF(4.5, 6.5), QPointF(19.5, 6.5))
    p.drawLine(QPointF(9.5, 6.5), QPointF(10, 4))
    p.drawLine(QPointF(10, 4), QPointF(14, 4))
    p.drawLine(QPointF(14, 4), QPointF(14.5, 6.5))
    path = QPainterPath()
    path.moveTo(6.5, 6.5)
    path.lineTo(7.5, 19.5)
    path.lineTo(16.5, 19.5)
    path.lineTo(17.5, 6.5)
    p.drawPath(path)
    p.drawLine(QPointF(10.3, 10), QPointF(10.5, 16))
    p.drawLine(QPointF(13.7, 10), QPointF(13.5, 16))


def _regions(p, c):
    fill = QColor(c)
    fill.setAlpha(110)
    p.setPen(QPen(c, 1.6))
    p.setBrush(fill)
    p.drawRoundedRect(QRectF(3, 3, 11, 10), 2, 2)
    p.drawRoundedRect(QRectF(9, 10, 12, 11), 2, 2)


def _fit(p, c):
    _stroke(p, c, 2.2)
    for x, y, dx, dy in ((4, 4, 1, 1), (20, 4, -1, 1), (4, 20, 1, -1), (20, 20, -1, -1)):
        p.drawLine(QPointF(x, y), QPointF(x + 5 * dx, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + 5 * dy))


def _help(p, c):
    _stroke(p, c, 2)
    p.drawEllipse(QRectF(3, 3, 18, 18))
    font = p.font()
    font.setBold(True)
    font.setPixelSize(13)
    p.setFont(font)
    p.drawText(QRectF(3, 3, 18, 18.5), Qt.AlignmentFlag.AlignCenter, "?")


def _restore(p, c):
    _stroke(p, c, 2.2)
    p.drawArc(QRectF(4.5, 4.5, 15, 15), 100 * 16, 280 * 16)
    _fill(p, c)
    _poly(p, (11.5, 1.8), (11.5, 9.2), (6.8, 5.5))


def _corner_arrows(p, c, outward: bool):
    _stroke(p, c, 2.2)
    # (corner, direction toward the centre)
    for (x, y), (dx, dy) in (((4, 4), (1, 1)), ((20, 4), (-1, 1)), ((4, 20), (1, -1)), ((20, 20), (-1, -1))):
        inner = (x + 5.5 * dx, y + 5.5 * dy)
        p.drawLine(QPointF(x, y), QPointF(*inner))
        tip = (x, y) if outward else inner
        sx, sy = (dx, dy) if outward else (-dx, -dy)
        p.drawLine(QPointF(*tip), QPointF(tip[0] + 4 * sx, tip[1]))
        p.drawLine(QPointF(*tip), QPointF(tip[0], tip[1] + 4 * sy))


def _expand(p, c):
    _corner_arrows(p, c, outward=True)


def _collapse(p, c):
    _corner_arrows(p, c, outward=False)


def _close(p, c):
    _stroke(p, c, 2.4)
    p.drawLine(QPointF(6.5, 6.5), QPointF(17.5, 17.5))
    p.drawLine(QPointF(17.5, 6.5), QPointF(6.5, 17.5))


def _unbounded(p, c):
    _stroke(p, c, 2.2)
    path = QPainterPath()
    path.moveTo(12, 12)
    path.cubicTo(15, 7, 21, 7, 21, 12)
    path.cubicTo(21, 17, 15, 17, 12, 12)
    path.cubicTo(9, 7, 3, 7, 3, 12)
    path.cubicTo(3, 17, 9, 17, 12, 12)
    p.drawPath(path)


def _box(p, c):
    fill = QColor(c)
    fill.setAlpha(70)
    p.setPen(QPen(c, 2))
    p.setBrush(fill)
    p.drawRoundedRect(QRectF(4.5, 6, 15, 12), 1.5, 1.5)


def _circle(p, c):
    fill = QColor(c)
    fill.setAlpha(70)
    p.setPen(QPen(c, 2))
    p.setBrush(fill)
    p.drawEllipse(QRectF(4.5, 4.5, 15, 15))


def _gaussian(p, c):
    fill = QColor(c)
    fill.setAlpha(70)
    path = QPainterPath()
    path.moveTo(2.5, 19)
    path.cubicTo(8, 19, 8.5, 5, 12, 5)
    path.cubicTo(15.5, 5, 16, 19, 21.5, 19)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(fill)
    p.drawPath(path)
    _stroke(p, c, 2)
    p.drawPath(path)


def _sun(p, c):
    _fill(p, c)
    p.drawEllipse(QRectF(7.5, 7.5, 9, 9))
    _stroke(p, c, 2)
    for i in range(8):
        a = i * math.pi / 4
        dx, dy = math.cos(a), math.sin(a)
        p.drawLine(QPointF(12 + 7 * dx, 12 + 7 * dy), QPointF(12 + 9.5 * dx, 12 + 9.5 * dy))


def _moon(p, c):
    path = QPainterPath()
    path.addEllipse(QRectF(4, 4, 16, 16))
    bite = QPainterPath()
    bite.addEllipse(QRectF(9, 1.5, 14, 14))
    _fill(p, c)
    p.drawPath(path.subtracted(bite))


def _bolt(p, c):
    _fill(p, c)
    _poly(p, (13.5, 2), (5, 13.5), (11, 13.5), (9.5, 22), (19, 9.5), (12.8, 9.5))


def _target(p, c):
    _stroke(p, c, 2)
    p.drawEllipse(QRectF(3.5, 3.5, 17, 17))
    p.drawEllipse(QRectF(8, 8, 8, 8))
    _fill(p, c)
    p.drawEllipse(QRectF(10.6, 10.6, 2.8, 2.8))


def _dots(p, c):
    _fill(p, c)
    for x, y, r in ((7, 8, 2.6), (15.5, 6.5, 2.2), (11, 15, 2.8), (18, 15.5, 2.3), (5.5, 17.5, 1.8)):
        p.drawEllipse(QPointF(x, y), r, r)


def _chain(p, c):
    fill = QColor(c)
    fill.setAlpha(60)
    p.setPen(QPen(c, 2))
    p.setBrush(fill)
    p.drawEllipse(QRectF(2.5, 7, 10, 10))
    p.drawEllipse(QRectF(11.5, 7, 10, 10))


def _tag(p, c):
    fill = QColor(c)
    fill.setAlpha(70)
    p.setPen(QPen(c, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(fill)
    _poly(p, (3.5, 4.5), (12, 4.5), (20.5, 13), (12.5, 21), (3.5, 12.5))
    _fill(p, c)
    p.drawEllipse(QPointF(8, 9), 1.7, 1.7)


_PAINTERS: Dict[str, _Painter] = {
    "play": _play, "pause": _pause, "step_forward": _step_forward, "step_back": _step_back,
    "to_end": _to_end, "to_start": _to_start, "pointer": _pointer, "add": _add, "remove": _remove,
    "folder": _folder, "sparkle": _sparkle, "trash": _trash, "regions": _regions, "fit": _fit,
    "help": _help, "restore": _restore, "expand": _expand, "collapse": _collapse, "close": _close,
    "unbounded": _unbounded, "box": _box, "circle": _circle, "gaussian": _gaussian, "sun": _sun,
    "moon": _moon, "bolt": _bolt, "target": _target, "dots": _dots, "chain": _chain, "tag": _tag,
}


def _pixmap(name: str, color: str, size: int) -> QPixmap:
    ratio = 2.0
    pixmap = QPixmap(int(size * ratio), int(size * ratio))
    pixmap.fill(Qt.GlobalColor.transparent)
    pixmap.setDevicePixelRatio(ratio)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 24.0, size / 24.0)
    _PAINTERS[name](painter, QColor(color))
    painter.end()
    return pixmap


@lru_cache(maxsize=None)
def _icon(name: str, color: str, disabled: str, size: int) -> QIcon:
    result = QIcon()
    result.addPixmap(_pixmap(name, color, size), QIcon.Mode.Normal)
    result.addPixmap(_pixmap(name, disabled, size), QIcon.Mode.Disabled)
    return result


def icon(name: str, role: str = "default", size: int = 24) -> QIcon:
    """Icon `name` in the active theme's colour for `role`, with a grey variant for the disabled state."""
    t = theme()
    return _icon(name, t.icon(role), t.icon("disabled"), size)


_ICON_PROPERTY = "themedIcon"


def set_icon(button: QAbstractButton, name: str, role: str = "default") -> None:
    """Give `button` a themed icon that `refresh_icons` repaints when the theme changes."""
    button.setProperty(_ICON_PROPERTY, (name, role))
    button.setIcon(icon(name, role))


def refresh_icons(root: QWidget) -> None:
    """Repaint every icon set with `set_icon` below `root` in the active theme's colours."""
    for button in root.findChildren(QAbstractButton):
        spec = button.property(_ICON_PROPERTY)
        if spec:
            button.setIcon(icon(*spec))
