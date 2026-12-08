from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from gui.controllers.application_controller import ApplicationController
from gui.main_window import MainWindow
from gui.theme import apply_theme


def main() -> int:
    app = QApplication(sys.argv)
    apply_theme(app, "dark")
    controller = ApplicationController()
    window = MainWindow(controller)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
