from __future__ import annotations

from PyQt6.QtGui import QColor

_COLORS = [
    "#4e9af1", "#f1a14e", "#5fd38d", "#e86a92", "#b07cf0",
    "#e5d44e", "#4ed1d1", "#f06a4e", "#9acd32", "#c98bdb",
]

STATE_COLORS = {
    "active": "#ffd54a",
    "rejected": "#ff5252",
    "resonant": "#3ddc84",
}


def category_color(category_id: int) -> QColor:
    return QColor(_COLORS[category_id % len(_COLORS)])
