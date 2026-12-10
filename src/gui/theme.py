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
    play, pause = t.icon("play"), t.icon("pause")
    return f"""
QWidget {{ font-size:13px; }}
QMainWindow {{ background:{t.window}; }}
#Panel {{ background:{t.panel}; border:1px solid {t.panel_border}; border-radius:12px; }}
#PanelTitle {{ font-size:14px; font-weight:700; color:{t.title}; }}
#Hint {{ font-size:11px; color:{t.muted}; }}
#Muted {{ color:{t.muted}; }}
#Caption {{ color:{t.muted}; font-weight:600; }}
#NowLabel {{ font-size:12px; background:{t.now_bg}; border:1px solid {t.now_border}; border-radius:9px;
            padding:7px 10px; }}
#SampleTitle {{ font-size:13px; font-weight:600; }}
#InspectorCard {{ background:{t.card_bg}; border:1px solid {t.card_border}; border-radius:12px; }}
#InspectorCard QLabel {{ background:transparent; }}
#Separator {{ color:{t.separator}; }}

QPushButton {{ background:{t.button}; border:1px solid {t.button_border}; border-radius:7px; padding:5px 12px; }}
QPushButton:hover {{ background:{t.button_hover}; }}
QPushButton:disabled {{ color:{t.disabled}; background:{t.button_disabled}; }}
QToolButton {{ border:1px solid transparent; border-radius:7px; padding:3px; }}
QToolButton:hover {{ background:{t.tool_hover}; border-color:{t.button_border}; }}
QToolButton#ToolChip {{ background:{t.chip}; border:1px solid {t.chip_border}; border-radius:8px; padding:4px 10px; }}
QToolButton#ToolChip:hover {{ background:{t.chip_hover}; }}
QToolButton#ToolChip:checked {{ background:{t.chip_checked}; }}
{chips}
QToolButton:disabled {{ color:{t.icon('disabled')}; }}

/* Segmented controls: algorithm tabs, animation speed */
#Segmented {{ background:{t.chip}; border:1px solid {t.chip_border}; border-radius:10px; }}
QToolButton#Segment {{ background:transparent; border:none; border-radius:7px; padding:5px 10px;
                       color:{t.muted}; font-weight:600; }}
QToolButton#Segment:hover {{ background:{t.chip_hover}; color:{t.text}; }}
QToolButton#Segment:checked {{ background:{t.accent_bg}; color:{t.accent}; }}

/* Class chips of the add tool (supervised algorithms) */
#ClassPicker {{ background:{t.card_bg}; border:1px solid {t.card_border}; border-radius:10px; }}
#ClassPicker QLabel {{ background:transparent; }}
QToolButton#ClassChip {{ background:{t.chip}; border:1px solid {t.chip_border}; border-radius:7px; padding:2px 8px;
    min-width:14px; }}
QToolButton#ClassChip:hover {{ background:{t.chip_hover}; }}
QToolButton#ClassChip:checked {{ background:{t.accent_bg}; border-color:{t.accent}; color:{t.accent}; }}

/* Parameters */
#SymbolBadge {{ background:{t.accent_bg}; color:{t.accent}; border-radius:6px; padding:1px 5px;
                font-weight:700; }}
#ParamName {{ color:{t.text}; font-weight:500; }}
QDoubleSpinBox#ValueBox, QSpinBox {{ background:{t.base}; border:1px solid {t.chip_border}; border-radius:7px;
                                     padding:3px 7px; font-weight:600; selection-background-color:{t.accent};
                                     selection-color:{t.on_accent}; }}
QDoubleSpinBox#ValueBox::up-button, QDoubleSpinBox#ValueBox::down-button {{ width:0; border:none; }}
QDoubleSpinBox#ValueBox:hover, QSpinBox:hover {{ border-color:{t.button_border}; }}
QDoubleSpinBox#ValueBox:focus, QSpinBox:focus {{ border-color:{t.accent}; }}
#FormScroll, #FormScroll > QWidget > QWidget, #FormHolder {{ background:transparent; }}

QSlider {{ min-height:22px; }}
QSlider::groove:horizontal {{ height:4px; background:{t.track}; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:{t.accent}; border-radius:2px; }}
QSlider::add-page:horizontal {{ background:{t.track}; border-radius:2px; }}
QSlider::handle:horizontal {{ background:{t.handle}; border:2px solid {t.accent}; width:10px; height:10px;
                              margin:-5px 0; border-radius:7px; }}
QSlider::handle:horizontal:hover {{ background:{t.accent}; }}
QSlider::sub-page:horizontal:disabled {{ background:{t.track}; }}
QSlider::handle:horizontal:disabled {{ border-color:{t.track}; }}

/* Simulation */
QToolButton#PlayButton {{ background:{play}; border:none; border-radius:18px; }}
QToolButton#PlayButton:hover {{ border:2px solid {t.title}; }}
QToolButton#PlayButton[playing="true"] {{ background:{pause}; }}
QToolButton#PlayButton:disabled {{ background:{t.track}; }}
QProgressBar#SlimProgress {{ background:{t.track}; border:none; border-radius:1px; }}
QProgressBar#SlimProgress::chunk {{ background:{t.accent}; border-radius:1px; }}
QToolButton#CardAction {{ background:{t.chip}; border:1px solid {t.chip_border}; border-radius:8px; }}
QToolButton#CardAction:hover {{ background:{t.chip_hover}; border-color:{t.accent}; }}
QToolButton#CardAction:disabled {{ background:transparent; border-color:{t.chip_border}; }}
QToolButton#ThemeButton {{ margin:2px 8px; padding:4px; border:1px solid {t.chip_border}; border-radius:14px;
                           background:{t.chip}; }}
QToolButton#ThemeButton:hover {{ border-color:{t.icon('theme')}; }}

/* Lists, menus, scroll bars */
QTreeWidget, QListWidget, QPlainTextEdit, QTextBrowser {{ background:{t.list_bg}; border:1px solid {t.now_border};
                                                         border-radius:8px; }}
QTreeView::item {{ padding:1px 0; }}
QTreeView::item:selected {{ background:{t.accent_bg}; color:{t.text}; }}
QHeaderView::section {{ background:{t.header_bg}; color:{t.muted}; border:none; padding:4px 6px; font-weight:600; }}
QMenuBar {{ background:{t.window}; padding:2px 6px; }}
QMenuBar::item {{ padding:4px 10px; border-radius:6px; background:transparent; }}
QMenuBar::item:selected {{ background:{t.chip_hover}; }}
QMenu {{ background:{t.panel}; border:1px solid {t.panel_border}; border-radius:10px; padding:5px; }}
QMenu::item {{ padding:5px 24px 5px 14px; border-radius:6px; }}
QMenu::item:selected {{ background:{t.accent_bg}; color:{t.accent}; }}
QMenu::separator {{ height:1px; background:{t.separator}; margin:4px 8px; }}
QScrollBar:vertical {{ background:transparent; width:10px; margin:2px; }}
QScrollBar::handle:vertical {{ background:{t.track}; border-radius:3px; min-height:28px; }}
QScrollBar::handle:vertical:hover {{ background:{t.button_border}; }}
QScrollBar:horizontal {{ background:transparent; height:10px; margin:2px; }}
QScrollBar::handle:horizontal {{ background:{t.track}; border-radius:3px; min-width:28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width:0; height:0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background:transparent; }}
QSplitter::handle {{ background:transparent; }}
QStatusBar {{ color:{t.muted}; }}
QToolTip {{ background:{t.button}; color:{t.text}; border:1px solid {t.button_border}; padding:6px 8px;
            border-radius:6px; }}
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
