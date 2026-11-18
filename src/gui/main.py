from __future__ import annotations

import sys

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

from gui.controllers.application_controller import ApplicationController
from gui.main_window import MainWindow

_STYLE = """
#Panel { background:#0b0b0b; border:1px solid #262626; border-radius:8px; }
#PanelTitle { font-size:15px; font-weight:600; color:#f0f0f0; }
#PanelSubtitle { font-size:11px; color:#9a9a9a; }
#AppTitle { font-size:18px; font-weight:600; color:#f5f5f5; }
QPushButton { background:#1c1c1c; border:1px solid #333; border-radius:5px; padding:5px 12px; }
QPushButton:hover { background:#262626; }
QPushButton:disabled { color:#666; background:#141414; }
QListWidget, QPlainTextEdit { background:#080808; border:1px solid #262626; }
QSplitter::handle { background:transparent; }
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
