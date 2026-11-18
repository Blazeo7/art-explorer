from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QAbstractSpinBox, QCheckBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QWidget

from art.algorithms.fuzzy_art import FuzzyARTParameters
from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel


class ParameterForm(QWidget):
    """Fuzzy ART parameter editor (reused by the panel and the dialog)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)

        self.alpha = QDoubleSpinBox()
        self.alpha.setDecimals(6)
        self.alpha.setRange(1e-6, 100.0)
        self.alpha.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.alpha.setToolTip("Choice parameter α > 0")

        self.beta = QDoubleSpinBox()
        self.beta.setDecimals(3)
        self.beta.setRange(0.001, 1.0)
        self.beta.setSingleStep(0.05)
        self.beta.setToolTip("Learning rate β in (0, 1]; 1 = fast learning")

        self.rho = QDoubleSpinBox()
        self.rho.setDecimals(3)
        self.rho.setRange(0.0, 1.0)
        self.rho.setSingleStep(0.05)
        self.rho.setToolTip("Vigilance ρ in [0, 1]")

        self.complement = QCheckBox("Complement coding")
        self.complement.setToolTip("Transform inputs x into (x, 1 − x)")

        for box in (self.alpha, self.beta, self.rho):
            box.setKeyboardTracking(False)

        form.addRow("α  Choice parameter", self.alpha)
        form.addRow("β  Learning rate", self.beta)
        form.addRow("ρ  Vigilance", self.rho)
        form.addRow("", self.complement)
        self.set_parameters(FuzzyARTParameters())

    def parameters(self) -> FuzzyARTParameters:
        return FuzzyARTParameters(alpha=self.alpha.value(), beta=self.beta.value(), rho=self.rho.value(), complement_coding=self.complement.isChecked())

    def set_parameters(self, params: FuzzyARTParameters) -> None:
        self.alpha.setValue(params.alpha)
        self.beta.setValue(params.beta)
        self.rho.setValue(params.rho)
        self.complement.setChecked(params.complement_coding)

    def set_editable(self, editable: bool) -> None:
        for w in (self.alpha, self.beta, self.rho, self.complement):
            w.setEnabled(editable)


class ParameterPanel(BasePanel):
    parameters_applied = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__("Parameters", "α · β · ρ — Algorithm configuration", parent)
        self.form = ParameterForm()
        self.body.addWidget(self.form)

        row = QHBoxLayout()
        self.apply_btn = QPushButton("Apply")
        self.defaults_btn = QPushButton("Defaults")
        row.addWidget(self.apply_btn)
        row.addWidget(self.defaults_btn)
        row.addStretch(1)
        self.body.addLayout(row)

        self.lock_label = QLabel("Locked during execution — reset to edit.")
        self.lock_label.setObjectName("PanelSubtitle")
        self.lock_label.setVisible(False)
        self.body.addWidget(self.lock_label)
        self.body.addStretch(1)

        self.apply_btn.clicked.connect(self._apply)
        self.defaults_btn.clicked.connect(lambda: self.form.set_parameters(FuzzyARTParameters()))

    def try_parameters(self) -> Optional[FuzzyARTParameters]:
        try:
            return self.form.parameters()
        except ValueError:
            return None

    def build_parameters(self) -> Optional[FuzzyARTParameters]:
        try:
            return self.form.parameters()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid parameters", str(exc))
            return None

    def set_parameters(self, params: FuzzyARTParameters) -> None:
        self.form.set_parameters(params)

    def update_view(self, view: ExecutionView) -> None:
        editable = view.config_editable
        self.form.set_editable(editable)
        self.apply_btn.setEnabled(editable)
        self.defaults_btn.setEnabled(editable)
        self.lock_label.setVisible(not editable)

    def _apply(self) -> None:
        params = self.build_parameters()
        if params is not None:
            self.parameters_applied.emit(params)
