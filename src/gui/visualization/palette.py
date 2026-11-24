from __future__ import annotations

from PyQt6.QtGui import QColor

_COLORS = [
    "#4e9af1", "#f1a14e", "#5fd38d", "#e86a92", "#b07cf0",
    "#e5d44e", "#4ed1d1", "#f06a4e", "#9acd32", "#c98bdb",
]

BACKGROUND = "#0b0b0b"
TEXT = "#e6e6e6"
MUTED = "#8a8a8a"
UNPROCESSED = "#9a9a9a"
CURRENT = "#ffd54a"

# Meaning of a category / event during the search for the current input.
STATE_COLORS = {
    "active": "#ffd54a",
    "rejected": "#ff5f5f",
    "resonant": "#3ddc84",
}
TONE_COLORS = {**STATE_COLORS, "neutral": "#9fb3c8"}

# Execution status: (background, foreground, label)
STATUS_STYLES = {
    "empty": ("#262626", "#bdbdbd", "No points"),
    "ready": ("#12301a", "#3ddc84", "Ready"),
    "running": ("#10263d", "#6ab0ff", "Running"),
    "paused": ("#3a2e10", "#ffc857", "Paused"),
    "completed": ("#2a1a3d", "#c9a0ff", "Completed"),
}


def category_color(category_id: int) -> QColor:
    return QColor(_COLORS[category_id % len(_COLORS)])


def category_hex(category_id: int) -> str:
    return _COLORS[category_id % len(_COLORS)]
