from __future__ import annotations

import math
from typing import Any, Dict, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QLabel,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from gui.algorithms.base import AlgorithmAdapter, ParameterSpec
from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel
from gui.widgets.execution_bar import tool_button


_LOG_TICKS_PER_DECADE = 100


class _FloatEditor:
    """Spin box (and optional slider) for one float parameter.

    A linear slider has one tick per last decimal; a logarithmic one (`spec.log`)
    has _LOG_TICKS_PER_DECADE ticks per power of ten.
    """

    def __init__(self, spec: ParameterSpec, on_commit) -> None:
        self.spec = spec
        self._scale = 10 ** spec.decimals
        if spec.log:
            self._log_min = math.log10(spec.minimum)
            self._log_max = math.log10(spec.maximum)
        self.spin = QDoubleSpinBox()
        self.spin.setDecimals(spec.decimals)
        self.spin.setRange(spec.minimum, spec.maximum)
        self.spin.setSingleStep(spec.step)
        self.spin.setKeyboardTracking(False)
        self.spin.setFixedWidth(84)
        if not spec.slider or spec.log:
            self.spin.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        if spec.special_text:
            self.spin.setSpecialValueText(spec.special_text)
        self.slider: Optional[QSlider] = None
        if spec.slider:
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(self._to_tick(spec.minimum), self._to_tick(spec.maximum))
            self.slider.setTracking(False)  # commit on release; the spin box follows live
            self.slider.sliderMoved.connect(lambda t: self._show(self._from_tick(t)))
            self.slider.valueChanged.connect(lambda t: self._commit(self._from_tick(t), on_commit))
        self.spin.valueChanged.connect(lambda v: self._commit(v, on_commit))

    def _to_tick(self, value: float) -> int:
        if not self.spec.log:
            return round(value * self._scale)
        value = min(max(value, self.spec.minimum), self.spec.maximum)
        return round((math.log10(value) - self._log_min) * _LOG_TICKS_PER_DECADE)

    def _from_tick(self, tick: int) -> float:
        if not self.spec.log:
            return tick / self._scale
        value = 10 ** (self._log_min + tick / _LOG_TICKS_PER_DECADE)
        digits = 1 - math.floor(math.log10(value))  # two significant digits: 0.00031, 0.42, 7.5, 120
        return float(round(value, min(digits, self.spec.decimals)))

    def _show(self, value: float) -> None:
        self.spin.blockSignals(True)
        self.spin.setValue(value)
        self.spin.blockSignals(False)

    def _commit(self, value: float, on_commit) -> None:
        self.set_value(value)
        on_commit()

    def value(self) -> float:
        return round(self.spin.value(), self.spec.decimals)

    def set_value(self, value: float) -> None:
        self._show(float(value))
        if self.slider is not None:
            self.slider.blockSignals(True)
            self.slider.setValue(self._to_tick(float(value)))
            self.slider.blockSignals(False)


class ParameterForm(QWidget):
    """Editor generated from an adapter's ParameterSpecs. Emits values on every committed change."""

    values_changed = pyqtSignal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(0, 0, 0, 0)
        self._container: Optional[QWidget] = None
        self._grid: Optional[QGridLayout] = None
        self._editors: Dict[str, Any] = {}
        self._adapter: Optional[AlgorithmAdapter] = None
        self._unbounded = False

    def set_adapter(self, adapter: AlgorithmAdapter, unbounded: bool = False) -> None:
        if adapter is self._adapter and unbounded == self._unbounded:
            return
        self._adapter = adapter
        self._unbounded = unbounded
        # Rebuild in a fresh container so no rows or widgets of the previous algorithm linger.
        if self._container is not None:
            self._container.hide()
            self._outer.removeWidget(self._container)
            self._container.deleteLater()
        self._container = QWidget()
        self._grid = QGridLayout(self._container)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(2)
        self._outer.addWidget(self._container)
        self._editors.clear()
        row = 0
        for spec in adapter.parameters:
            if spec.unbounded_only and not unbounded:
                continue
            if spec.kind == "bool":
                box = QCheckBox(spec.label)
                box.setToolTip(spec.hint)
                box.toggled.connect(self._emit)
                self._grid.addWidget(box, row, 0, 1, 3)
                self._editors[spec.key] = box
                row += 1
            else:
                editor = _FloatEditor(spec, self._emit)
                name = QLabel(f"<b>{spec.symbol}</b>&nbsp;&nbsp;{spec.label}" if spec.symbol else spec.label)
                name.setToolTip(spec.hint)
                self._grid.addWidget(name, row, 0)
                if editor.slider is not None:
                    self._grid.addWidget(editor.slider, row, 1)
                self._grid.addWidget(editor.spin, row, 2)
                self._editors[spec.key] = editor
                row += 1
            hint = QLabel(spec.hint)
            hint.setObjectName("Hint")
            hint.setWordWrap(True)
            self._grid.addWidget(hint, row, 0, 1, 3)
            row += 1
            self._grid.setRowMinimumHeight(row, 6)
            row += 1
        self._grid.setColumnStretch(1, 1)
        self.set_values(adapter.default_values())

    def values(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, editor in self._editors.items():
            result[key] = editor.isChecked() if isinstance(editor, QCheckBox) else editor.value()
        return result

    def set_values(self, values: Dict[str, Any]) -> None:
        for key, value in values.items():
            editor = self._editors.get(key)
            if editor is None:
                continue
            if isinstance(editor, QCheckBox):
                editor.blockSignals(True)
                editor.setChecked(bool(value))
                editor.blockSignals(False)
            else:
                editor.set_value(value)

    def _emit(self, *_args) -> None:
        self.values_changed.emit(self.values())


class ParameterPanel(BasePanel):
    """Algorithm selector and its parameters. Changes apply immediately."""

    algorithm_selected = pyqtSignal(str)
    parameters_changed = pyqtSignal(dict)
    help_requested = pyqtSignal()

    def __init__(self, algorithms, parent=None) -> None:
        super().__init__("Algorithm", parent)
        self._adapter: Optional[AlgorithmAdapter] = None

        self.help_btn = tool_button("help", "How does this algorithm work? (F1)", "accent", 20)
        self.defaults_btn = tool_button("restore", "Restore default parameters", "neutral", 18)
        self.add_header_widget(self.defaults_btn)
        self.add_header_widget(self.help_btn)

        self.combo = QComboBox()
        for adapter in algorithms:
            self.combo.addItem(adapter.name, adapter.key)
        self.combo.setToolTip("ART variant to run" if self.combo.count() > 1 else "More ART variants will appear here")
        self.body.addWidget(self.combo)

        self.summary = QLabel("")
        self.summary.setObjectName("Hint")
        self.summary.setWordWrap(True)
        self.body.addWidget(self.summary)
        self.body.addSpacing(4)

        self.form = ParameterForm()
        holder = QWidget()
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(0, 0, 4, 0)
        holder_layout.addWidget(self.form)
        holder_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        self.body.addWidget(scroll, 1)

        self.combo.currentIndexChanged.connect(lambda _i: self.algorithm_selected.emit(self.combo.currentData()))
        self.form.values_changed.connect(self.parameters_changed)
        self.defaults_btn.clicked.connect(self._restore_defaults)
        self.help_btn.clicked.connect(self.help_requested)

    def update_view(self, view: ExecutionView) -> None:
        adapter = view.algorithm
        if adapter is not self._adapter:
            self._adapter = adapter
            self.combo.blockSignals(True)
            self.combo.setCurrentIndex(max(0, self.combo.findData(adapter.key)))
            self.combo.blockSignals(False)
            self.summary.setText(adapter.summary)
        self.form.set_adapter(adapter, view.unbounded)
        shown = {k: v for k, v in view.parameter_values.items() if k in self.form.values()}
        if self.form.values() != shown:
            self.form.set_values(shown)

    def _restore_defaults(self) -> None:
        if self._adapter is not None:
            self.parameters_changed.emit(self._adapter.default_values())
