from __future__ import annotations

from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class BasePanel(QFrame):
    """Card used by all panels: an optional title row followed by `body`."""

    def __init__(self, title: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(6)

        self.header = QHBoxLayout()
        self.header.setSpacing(6)
        self._title = QLabel(title)
        self._title.setObjectName("PanelTitle")
        self.header.addWidget(self._title)
        self.header.addStretch(1)
        if title:
            outer.addLayout(self.header)

        self.body = QVBoxLayout()
        self.body.setSpacing(6)
        outer.addLayout(self.body, 1)

    def add_header_widget(self, widget: QWidget) -> None:
        self.header.addWidget(widget)

    def apply_theme(self) -> None:
        """Called after the colour theme changed, before the next `update_view`; custom-painted panels repaint."""
