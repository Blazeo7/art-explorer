from __future__ import annotations

import sys

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

from gui.controllers.application_controller import ApplicationController
from gui.main_window import MainWindow

_STYLE = """
#Panel { background:#0b0b0b; border:1px solid #262626; border-radius:8px; }
#PanelTitle { font-size:14px; font-weight:600; color:#f0f0f0; }
#Hint { font-size:11px; color:#8a8a8a; }
#Muted { color:#8a8a8a; }
#NowLabel { font-size:12px; background:#111; border:1px solid #222; border-radius:6px; padding:5px 8px; }
#SampleTitle { font-size:13px; font-weight:600; }
#InspectorCard { background:rgba(17, 17, 17, 235); border:1px solid #333; border-radius:8px; }
#InspectorCard QLabel { background:transparent; }
#Separator { color:#2a2a2a; }
QPushButton { background:#1c1c1c; border:1px solid #333; border-radius:5px; padding:5px 12px; }
QPushButton:hover { background:#262626; }
QPushButton:disabled { color:#666; background:#141414; }
QToolButton { border:1px solid transparent; border-radius:6px; padding:3px; }
QToolButton:hover { background:#1f1f1f; border-color:#333; }
QToolButton#ToolChip { background:#151515; border:1px solid #2c2c2c; padding:4px 9px; }
QToolButton#ToolChip:hover { background:#202020; }
QToolButton#ToolChip:checked { background:#1d2430; }
QToolButton:disabled { color:#555; }
QTreeWidget, QListWidget, QPlainTextEdit, QTextBrowser { background:#080808; border:1px solid #222; }
QHeaderView::section { background:#111; color:#8a8a8a; border:none; padding:3px 6px; }
QSplitter::handle { background:transparent; }
QToolTip { background:#1c1c1c; color:#e6e6e6; border:1px solid #333; padding:4px; }
"""


def apply_dark_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    p = QPalette()
    roles = {
        QPalette.ColorRole.Window: "#000000",
        QPalette.ColorRole.WindowText: "#e6e6e6",
        QPalette.ColorRole.Base: "#101010",
        QPalette.ColorRole.AlternateBase: "#161616",
        QPalette.ColorRole.Text: "#e6e6e6",
        QPalette.ColorRole.Button: "#1c1c1c",
        QPalette.ColorRole.ButtonText: "#e6e6e6",
        QPalette.ColorRole.ToolTipBase: "#1c1c1c",
        QPalette.ColorRole.ToolTipText: "#e6e6e6",
        QPalette.ColorRole.Highlight: "#2d6cdf",
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.PlaceholderText: "#777777",
    }
    for role, color in roles.items():
        p.setColor(role, QColor(color))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#666666"))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#666666"))
    app.setPalette(p)
    app.setStyleSheet(_STYLE)


def main() -> int:
    app = QApplication(sys.argv)
    apply_dark_theme(app)
    controller = ApplicationController()
    window = MainWindow(controller)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
