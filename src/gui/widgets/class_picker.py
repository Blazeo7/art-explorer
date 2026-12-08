"""Floating chips that pick the class of points added by clicking (supervised algorithms)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QLabel, QToolButton

from gui.visualization.palette import category_color

NEW_CLASS = "new"
NO_CLASS = "none"


def _dot(label: int, size: int = 12) -> QIcon:
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2.0)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(category_color(label))
    painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.end()
    return QIcon(pixmap)


class ClassPicker(QFrame):
    """One chip per class, one for a new class and one for test points without a class.

    Emits the chosen class, or None for "no class".
    """

    label_chosen = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("ClassPicker")
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(10, 6, 8, 6)
        self._row.setSpacing(4)
        title = QLabel("Class")
        title.setObjectName("Caption")
        title.setToolTip("Class of the points you add. ARTMAP learns from points with a class and only "
                         "classifies points without one.")
        self._row.addWidget(title)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.buttons: Dict[object, QToolButton] = {}
        self._classes: tuple = ()

    def set_classes(self, classes: Sequence[int], current: Optional[int]) -> None:
        classes = tuple(sorted(set(classes) | ({current} if current is not None else set())))
        if classes != self._classes or not self.buttons:
            self._rebuild(classes)
        key = NO_CLASS if current is None else current
        button = self.buttons.get(key)
        if button is not None and not button.isChecked():
            button.setChecked(True)

    def _rebuild(self, classes: tuple) -> None:
        for button in self.buttons.values():
            self._group.removeButton(button)
            button.deleteLater()
        self.buttons = {}
        self._classes = classes
        for label in classes:
            self._add(label, str(label), f"Add points of class {label}", _dot(label))
        new = max(classes, default=-1) + 1
        self._add(NEW_CLASS, "+", f"Start a new class ({new})", None)
        self._add(NO_CLASS, "?", "Add test points without a class: they are classified, not learned", None)
        self.adjustSize()

    def _add(self, key, text: str, tooltip: str, icon: Optional[QIcon]) -> None:
        button = QToolButton()
        button.setObjectName("ClassChip")
        button.setCheckable(key != NEW_CLASS)
        button.setText(text)
        button.setToolTip(tooltip)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if icon is not None:
            button.setIcon(icon)
            button.setIconSize(QSize(12, 12))
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._group.addButton(button)
        self._row.addWidget(button)
        self.buttons[key] = button
        button.clicked.connect(lambda _checked=False, k=key: self._on_click(k))

    def _on_click(self, key) -> None:
        if key == NEW_CLASS:
            self.label_chosen.emit(max(self._classes, default=-1) + 1)
        else:
            self.label_chosen.emit(None if key == NO_CLASS else key)
