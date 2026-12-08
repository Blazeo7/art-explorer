from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from gui.controllers.application_controller import ApplicationController
from gui.main_window import MainWindow
from gui.theme import apply_theme, requested_theme

_THEME_FLAGS = ("--light", "--dark")


def main() -> int:
    """Start the GUI. `--light` / `--dark` (or ART_THEME=light) pick the starting colour theme."""
    theme_name = requested_theme(sys.argv)
    app = QApplication([arg for arg in sys.argv if arg not in _THEME_FLAGS])
    apply_theme(app, theme_name)
    controller = ApplicationController()
    window = MainWindow(controller)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
