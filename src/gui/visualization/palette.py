"""Colour themes. Every colour the GUI paints comes from the active `Theme`.

Widgets read `theme()` when they draw, so switching with `set_theme` (see `gui.theme.apply_theme`)
followed by a re-render repaints everything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

from PyQt6.QtGui import QColor

RGBA = Tuple[int, int, int, int]


@dataclass(frozen=True)
class Theme:
    name: str
    categories: Tuple[str, ...]

    # Window chrome (QPalette + QSS)
    window: str
    panel: str
    panel_border: str
    base: str            # inputs
    list_bg: str         # trees, lists, text browsers
    alt_base: str
    text: str
    title: str
    muted: str
    disabled: str
    highlight: str
    highlighted_text: str
    now_bg: str
    now_border: str
    card_bg: str         # rgba(...) for the in-plot inspector card
    card_border: str
    separator: str
    button: str
    button_hover: str
    button_border: str
    button_disabled: str
    tool_hover: str
    chip: str
    chip_border: str
    chip_hover: str
    chip_checked: str
    header_bg: str
    accent: str          # selected tab, switch, slider fill
    accent_bg: str       # background of a selected segment
    on_accent: str       # text / icons drawn on the accent colour
    track: str           # slider groove, switch off, progress background
    handle: str          # slider handle and switch knob

    # Icon colours by role (tool buttons, chips)
    icons: Mapping[str, str]

    # Meaning of a category / event during the search for the current input
    states: Mapping[str, str]   # active / rejected / resonant
    neutral_tone: str
    # Execution status: (background, foreground)
    status: Mapping[str, Tuple[str, str]]
    # Point status in the inspector card
    point_status: Mapping[str, str]

    # Dataset plot
    plot_bg: str
    axis: str
    frame: str
    unprocessed: str
    unprocessed_fill: RGBA
    point_outline: RGBA
    current: str
    selection: str           # selected point / category outline
    selection_fill: RGBA
    hover: str
    center_outline: str
    center_lighter: int      # QColor.lighter factor for the × fill (100 = unchanged)
    region_lighter: int
    region_alpha: int
    shape_fill_alpha: int
    reach_alpha: int  # dotted lower-vigilance outline of dual vigilance categories
    region_faded_alpha: int  # region cells where a point only passes the lower vigilance
    ring_fill_alpha: int  # fill of a labeled point not presented yet (a ring in its class colour)
    probe_bg: RGBA           # label of the right-drag probe

    # Network view
    net_text: str
    f1_fill: str
    f1_pen: str
    f2_pen: str
    faint_edge: RGBA
    uncommitted: str

    # Phase strip
    phase_idle_bg: str
    phase_idle_fg: str
    phase_idle_border: str
    phase_arrow: str
    phase_lit_alpha: int

    # Event log
    log_text: str
    log_future: str
    log_current_bg: RGBA

    @property
    def tones(self) -> Dict[str, str]:
        return {**self.states, "neutral": self.neutral_tone}

    def icon(self, role: str) -> str:
        return self.icons.get(role, self.icons["default"])


_STATUS_LABELS = {
    "empty": "No points",
    "ready": "Ready",
    "running": "Running",
    "paused": "Paused",
    "completed": "Completed",
}

DARK = Theme(
    name="dark",
    categories=(
        "#4e9af1", "#f1a14e", "#5fd38d", "#e86a92", "#b07cf0",
        "#e5d44e", "#4ed1d1", "#f06a4e", "#9acd32", "#c98bdb",
        "#c8996a", "#8e8ef5",
    ),
    window="#000000",
    panel="#0b0b0b",
    panel_border="#262626",
    base="#101010",
    list_bg="#080808",
    alt_base="#161616",
    text="#e6e6e6",
    title="#f0f0f0",
    muted="#8a8a8a",
    disabled="#666666",
    highlight="#2d6cdf",
    highlighted_text="#ffffff",
    now_bg="#111111",
    now_border="#222222",
    card_bg="rgba(17, 17, 17, 235)",
    card_border="#333333",
    separator="#2a2a2a",
    button="#1c1c1c",
    button_hover="#262626",
    button_border="#333333",
    button_disabled="#141414",
    tool_hover="#1f1f1f",
    chip="#151515",
    chip_border="#2c2c2c",
    chip_hover="#202020",
    chip_checked="#1d2430",
    header_bg="#111111",
    accent="#8ab4f8",
    accent_bg="#1b2638",
    on_accent="#0b0b0b",
    track="#2a2a2a",
    handle="#e6e6e6",
    icons={
        "default": "#e6e6e6", "neutral": "#bdbdbd", "close": "#9a9a9a", "disabled": "#555555",
        "play": "#3ddc84", "pause": "#ffc857", "accent": "#8ab4f8",
        "load": "#f1a14e", "generate": "#b07cf0", "inspect": "#8ab4f8", "add": "#3ddc84",
        "remove": "#ff6b6b", "regions": "#e5d44e", "unbounded": "#4ed1d1",
        "on_accent": "#0b0b0b", "theme": "#ffc857",
    },
    states={"active": "#ffd54a", "rejected": "#ff5f5f", "resonant": "#3ddc84"},
    neutral_tone="#9fb3c8",
    status={
        "empty": ("#262626", "#bdbdbd"),
        "ready": ("#12301a", "#3ddc84"),
        "running": ("#10263d", "#6ab0ff"),
        "paused": ("#3a2e10", "#ffc857"),
        "completed": ("#2a1a3d", "#c9a0ff"),
    },
    point_status={"waiting": "#9a9a9a", "processing": "#ffd54a", "joined": "#3ddc84", "created": "#c98bdb"},
    plot_bg="#0b0b0b",
    axis="#969696",
    frame="#3a3a3a",
    unprocessed="#9a9a9a",
    unprocessed_fill=(150, 150, 150, 40),
    point_outline=(0, 0, 0, 160),
    current="#ffd54a",
    selection="#ffffff",
    selection_fill=(255, 255, 255, 30),
    hover="#ffffff",
    center_outline="#000000",
    center_lighter=135,
    region_lighter=115,
    region_alpha=62,
    shape_fill_alpha=22,
    reach_alpha=150,
    region_faded_alpha=22,
    ring_fill_alpha=45,
    probe_bg=(17, 17, 17, 230),
    net_text="#cfcfcf",
    f1_fill="#4e7ab0",
    f1_pen="#6f8fb8",
    f2_pen="#202020",
    faint_edge=(120, 120, 120, 35),
    uncommitted="#777777",
    phase_idle_bg="#161616",
    phase_idle_fg="#8a8a8a",
    phase_idle_border="#262626",
    phase_arrow="#3a3a3a",
    phase_lit_alpha=55,
    log_text="#cfcfcf",
    log_future="#4a4a4a",
    log_current_bg=(255, 213, 74, 38),
)

LIGHT = Theme(
    name="light",
    # Same hue order as the dark palette, darkened so fills, outlines and text read on white.
    categories=(
        "#1f6fd1", "#e07800", "#1e9e50", "#d6336c", "#8a4fd8",
        "#b59200", "#0b9aa5", "#d9481e", "#5f8f1a", "#b04fc4",
        "#8b5a2b", "#4b4fc9",
    ),
    window="#eceef1",
    panel="#ffffff",
    panel_border="#d5d8dd",
    base="#ffffff",
    list_bg="#ffffff",
    alt_base="#f4f5f7",
    text="#1f2328",
    title="#111418",
    muted="#646b74",
    disabled="#a0a4aa",
    highlight="#2d6cdf",
    highlighted_text="#ffffff",
    now_bg="#f4f5f7",
    now_border="#dcdfe3",
    card_bg="rgba(255, 255, 255, 240)",
    card_border="#c9cdd3",
    separator="#d5d8dd",
    button="#f4f5f7",
    button_hover="#e8eaee",
    button_border="#c9cdd3",
    button_disabled="#f4f5f7",
    tool_hover="#e8eaee",
    chip="#f4f5f7",
    chip_border="#d5d8dd",
    chip_hover="#e8eaee",
    chip_checked="#e3ecfb",
    header_bg="#f4f5f7",
    accent="#1a66d9",
    accent_bg="#e3ecfb",
    on_accent="#ffffff",
    track="#d5d8dd",
    handle="#ffffff",
    icons={
        "default": "#2b3036", "neutral": "#5f6670", "close": "#7a8089", "disabled": "#b8bcc2",
        "play": "#1a8f4a", "pause": "#c27c00", "accent": "#1a66d9",
        "load": "#d27000", "generate": "#7a45d0", "inspect": "#1a66d9", "add": "#1a8f4a",
        "remove": "#d93025", "regions": "#977800", "unbounded": "#0b8f99",
        "on_accent": "#ffffff", "theme": "#4b4fc9",
    },
    states={"active": "#b07a00", "rejected": "#d93025", "resonant": "#1a9b4b"},
    neutral_tone="#4f6378",
    status={
        "empty": ("#e6e8eb", "#555b63"),
        "ready": ("#dcf3e4", "#17773d"),
        "running": ("#dde8fb", "#1a5fc0"),
        "paused": ("#fbefd3", "#935f00"),
        "completed": ("#ece2fb", "#6a3fb5"),
    },
    point_status={"waiting": "#757b83", "processing": "#b07a00", "joined": "#1a8f4a", "created": "#8a4fd8"},
    plot_bg="#ffffff",
    axis="#5f6670",
    frame="#8a9099",
    unprocessed="#8a9099",
    unprocessed_fill=(150, 155, 160, 50),
    point_outline=(20, 20, 20, 170),
    current="#e0a000",
    selection="#111418",
    selection_fill=(0, 0, 0, 22),
    hover="#111418",
    center_outline="#111418",
    center_lighter=100,
    region_lighter=100,
    region_alpha=46,
    shape_fill_alpha=18,
    reach_alpha=170,
    region_faded_alpha=16,
    ring_fill_alpha=55,
    probe_bg=(255, 255, 255, 240),
    net_text="#30363d",
    f1_fill="#3d73c4",
    f1_pen="#2f5f9e",
    f2_pen="#ffffff",
    faint_edge=(90, 90, 90, 60),
    uncommitted="#8a9099",
    phase_idle_bg="#f4f5f7",
    phase_idle_fg="#646b74",
    phase_idle_border="#d5d8dd",
    phase_arrow="#b8bcc2",
    phase_lit_alpha=40,
    log_text="#30363d",
    log_future="#b8bcc2",
    log_current_bg=(255, 196, 0, 60),
)

THEMES: Dict[str, Theme] = {DARK.name: DARK, LIGHT.name: LIGHT}

_active: Theme = DARK


def theme() -> Theme:
    """The active theme."""
    return _active


def set_theme(value: Theme | str) -> Theme:
    """Make `value` (a Theme or its name) the active theme; widgets pick it up on their next repaint."""
    global _active
    _active = THEMES[value] if isinstance(value, str) else value
    return _active


def status_style(status: str) -> Tuple[str, str, str]:
    """(background, foreground, label) of the execution status pill."""
    key = status if status in _STATUS_LABELS else "ready"
    bg, fg = _active.status[key]
    return bg, fg, _STATUS_LABELS[key]


def category_color(category_id: int) -> QColor:
    return QColor(category_hex(category_id))


def category_hex(category_id: int) -> str:
    colors = _active.categories
    return colors[category_id % len(colors)]


def qcolor(rgba: RGBA) -> QColor:
    return QColor(*rgba)
