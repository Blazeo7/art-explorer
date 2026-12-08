"""Applies a colour theme (`gui.visualization.palette.Theme`) to the whole application."""

from __future__ import annotations

import os
from typing import Optional, Sequence

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

from gui.visualization.palette import THEMES, Theme, set_theme

ENV_VAR = "ART_THEME"
DEFAULT_THEME = "dark"


def stylesheet(t: Theme) -> str:
    chips = "\n".join(
        f'QToolButton#ToolChip[accent="{role}"]:checked {{ border-color:{color}; color:{color}; }}'
        for role, color in t.icons.items()
    )
    return f"""
#Panel {{ background:{t.panel}; border:1px solid {t.panel_border}; border-radius:8px; }}
#PanelTitle {{ font-size:14px; font-weight:600; color:{t.title}; }}
#Hint {{ font-size:11px; color:{t.muted}; }}
#Muted {{ color:{t.muted}; }}
#NowLabel {{ font-size:12px; background:{t.now_bg}; border:1px solid {t.now_border}; border-radius:6px;
            padding:5px 8px; }}
#SampleTitle {{ font-size:13px; font-weight:600; }}
#InspectorCard {{ background:{t.card_bg}; border:1px solid {t.card_border}; border-radius:8px; }}
#InspectorCard QLabel {{ background:transparent; }}
#Separator {{ color:{t.separator}; }}
QPushButton {{ background:{t.button}; border:1px solid {t.button_border}; border-radius:5px; padding:5px 12px; }}
QPushButton:hover {{ background:{t.button_hover}; }}
QPushButton:disabled {{ color:{t.disabled}; background:{t.button_disabled}; }}
QToolButton {{ border:1px solid transparent; border-radius:6px; padding:3px; }}
QToolButton:hover {{ background:{t.tool_hover}; border-color:{t.button_border}; }}
QToolButton#ToolChip {{ background:{t.chip}; border:1px solid {t.chip_border}; padding:4px 9px; }}
QToolButton#ToolChip:hover {{ background:{t.chip_hover}; }}
QToolButton#ToolChip:checked {{ background:{t.chip_checked}; }}
{chips}
QToolButton:disabled {{ color:{t.icon('disabled')}; }}
QTreeWidget, QListWidget, QPlainTextEdit, QTextBrowser {{ background:{t.list_bg}; border:1px solid {t.now_border}; }}
QHeaderView::section {{ background:{t.header_bg}; color:{t.muted}; border:none; padding:3px 6px; }}
QSplitter::handle {{ background:transparent; }}
QToolTip {{ background:{t.button}; color:{t.text}; border:1px solid {t.button_border}; padding:4px; }}
"""


def qpalette(t: Theme) -> QPalette:
    p = QPalette()
    roles = {
        QPalette.ColorRole.Window: t.window,
        QPalette.ColorRole.WindowText: t.text,
        QPalette.ColorRole.Base: t.base,
        QPalette.ColorRole.AlternateBase: t.alt_base,
        QPalette.ColorRole.Text: t.text,
        QPalette.ColorRole.Button: t.button,
        QPalette.ColorRole.ButtonText: t.text,
        QPalette.ColorRole.ToolTipBase: t.button,
        QPalette.ColorRole.ToolTipText: t.text,
        QPalette.ColorRole.Highlight: t.highlight,
        QPalette.ColorRole.HighlightedText: t.highlighted_text,
        QPalette.ColorRole.PlaceholderText: t.muted,
    }
    for role, color in roles.items():
        p.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.ButtonText, QPalette.ColorRole.Text):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(t.disabled))
    return p


def apply_theme(app: QApplication, value: Theme | str) -> Theme:
    """Activate a theme (or its name) and restyle the application's chrome.

    Custom-painted widgets read the active theme when they redraw; the panels' `apply_theme`
    hooks make them redraw.
    """
    t = set_theme(value)
    app.setStyle("Fusion")
    app.setPalette(qpalette(t))
    app.setStyleSheet(stylesheet(t))
    return t


def requested_theme(argv: Sequence[str], environ: Optional[dict] = None) -> str:
    """Theme name asked for on the command line (`--light` / `--dark`) or in $ART_THEME; dark otherwise."""
    if "--light" in argv:
        return "light"
    if "--dark" in argv:
        return "dark"
    name = (os.environ if environ is None else environ).get(ENV_VAR, "").strip().lower()
    return name if name in THEMES else DEFAULT_THEME
