from __future__ import annotations

from typing import Optional

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QMessageBox, QVBoxLayout

from art.algorithms.fuzzy_art import FuzzyARTParameters
from gui.panels.parameter_panel import ParameterForm


class ParameterDialog(QDialog):
    def __init__(self, initial: Optional[FuzzyARTParameters] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Fuzzy ART parameters")
        layout = QVBoxLayout(self)
        self.form = ParameterForm()
        if initial is not None:
            self.form.set_parameters(initial)
        layout.addWidget(self.form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def parameters(self) -> FuzzyARTParameters:
        return self.form.parameters()

    def _validate_and_accept(self) -> None:
        try:
            self.form.parameters()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid parameters", str(exc))
            return
        self.accept()
