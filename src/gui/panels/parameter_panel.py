from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from gui.algorithms.base import AlgorithmAdapter, ParameterSpec
from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel
from gui.widgets.controls import SegmentedControl, ToggleSwitch
from gui.widgets.execution_bar import tool_button

_LOG_TICKS_PER_DECADE = 100

DUAL_VIGILANCE_TIP = (
    "<b>Dual vigilance</b><br>Adds a lower vigilance ρ<sub>lb</sub>. A point that is too far for a category "
    "(match &lt; ρ<sub>ub</sub>) but still close (match ≥ ρ<sub>lb</sub>) starts a new category in the same "
    "<i>cluster</i>, so clusters (A, B, …) can take any shape."
)


def _tip(spec: ParameterSpec) -> str:
    title = f"<b>{spec.label}</b>" + (f" &nbsp;{spec.symbol}" if spec.symbol else "")
    return f"{title}<br>{spec.hint}" if spec.hint else title


class _FloatEditor:
    """Value box and optional slider for one float parameter.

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
        self.spin.setObjectName("ValueBox")
        self.spin.setDecimals(spec.decimals)
        self.spin.setRange(spec.minimum, spec.maximum)
        self.spin.setSingleStep(spec.step)
        self.spin.setKeyboardTracking(False)
        # (no visible arrows: the theme gives them zero width; NoButtons would collapse the field under QSS)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.spin.setFixedWidth(76)
        self.spin.setToolTip(_tip(spec) + "<br><i>Scroll or type to change.</i>")
        if not spec.slider or spec.log:
            self.spin.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        if spec.special_text:
            self.spin.setSpecialValueText(spec.special_text)
        self.slider: Optional[QSlider] = None
        if spec.slider:
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(self._to_tick(spec.minimum), self._to_tick(spec.maximum))
            self.slider.setTracking(False)  # commit on release; the value box follows live
            self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.slider.setCursor(Qt.CursorShape.PointingHandCursor)
            self.slider.setToolTip(_tip(spec) + ("<br><i>Logarithmic scale.</i>" if spec.log else ""))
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


def _name_label(spec: ParameterSpec) -> QWidget:
    """Symbol badge plus parameter name; the explanation is the tooltip."""
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(7)
    if spec.symbol:
        symbol = QLabel(spec.symbol)
        symbol.setObjectName("SymbolBadge")
        symbol.setAlignment(Qt.AlignmentFlag.AlignCenter)
        symbol.setMinimumWidth(26)
        row.addWidget(symbol)
    name = QLabel(spec.label)
    name.setObjectName("ParamName")
    row.addWidget(name, 1)
    box.setToolTip(_tip(spec))
    return box


class ParameterForm(QWidget):
    """Editor generated from an adapter's ParameterSpecs. Emits values on every committed change."""

    values_changed = pyqtSignal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(0, 0, 0, 0)
        self._container: Optional[QWidget] = None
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
        grid = QGridLayout(self._container)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(0)
        self._outer.addWidget(self._container)
        self._editors.clear()
        row = 0
        for spec in adapter.parameters:
            if spec.unbounded_only and not unbounded:
                continue
            if row:
                grid.setRowMinimumHeight(row, 10)
                row += 1
            grid.addWidget(_name_label(spec), row, 0)
            if spec.kind == "bool":
                switch = ToggleSwitch()
                switch.setToolTip(_tip(spec))
                switch.toggled.connect(self._emit)
                grid.addWidget(switch, row, 1, Qt.AlignmentFlag.AlignRight)
                self._editors[spec.key] = switch
                row += 1
                continue
            editor = _FloatEditor(spec, self._emit)
            grid.addWidget(editor.spin, row, 1, Qt.AlignmentFlag.AlignRight)
            row += 1
            if editor.slider is not None:
                grid.addWidget(editor.slider, row, 0, 1, 2)
                row += 1
            self._editors[spec.key] = editor
        grid.setColumnStretch(0, 1)
        self.set_values(adapter.default_values())

    def values(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, editor in self._editors.items():
            result[key] = editor.isChecked() if isinstance(editor, ToggleSwitch) else editor.value()
        return result

    def set_values(self, values: Dict[str, Any]) -> None:
        for key, value in values.items():
            editor = self._editors.get(key)
            if editor is None:
                continue
            if isinstance(editor, ToggleSwitch):
                editor.blockSignals(True)
                editor.setChecked(bool(value))
                editor.blockSignals(False)
            else:
                editor.set_value(value)

    def _emit(self, *_args) -> None:
        self.values_changed.emit(self.values())


class ParameterPanel(BasePanel):
    """Algorithm tabs, the dual vigilance switch and the parameters. Changes apply immediately."""

    algorithm_selected = pyqtSignal(str)
    dual_vigilance_toggled = pyqtSignal(bool)
    parameters_changed = pyqtSignal(dict)
    help_requested = pyqtSignal()

    def __init__(self, algorithms, parent=None) -> None:
        super().__init__("Algorithm", parent)
        self._adapter: Optional[AlgorithmAdapter] = None
        self._algorithms: List[AlgorithmAdapter] = list(algorithms)

        self.help_btn = tool_button("help", "How does this algorithm work? (F1)", "accent", 20)
        self.defaults_btn = tool_button("restore", "Restore default parameters", "neutral", 18)
        self.add_header_widget(self.defaults_btn)
        self.add_header_widget(self.help_btn)

        families: Dict[str, AlgorithmAdapter] = {}  # family → its plain variant (it describes the tab)
        for adapter in sorted(self._algorithms, key=lambda a: a.dual):
            families.setdefault(adapter.family, adapter)
        families = {a.family: families[a.family] for a in self._algorithms if a.family in families}
        segments = [
            (family, family.removesuffix(" ART"), adapter.icon or None, f"<b>{family}</b><br>{adapter.summary}")
            for family, adapter in families.items()
        ]
        self.tabs = SegmentedControl(segments)
        self.body.addWidget(self.tabs)

        dual_row = QFrame()
        dual_row.setObjectName("OptionRow")
        dual_row.setToolTip(DUAL_VIGILANCE_TIP)
        row = QHBoxLayout(dual_row)
        row.setContentsMargins(10, 6, 10, 6)
        title = QLabel("Dual vigilance")
        title.setObjectName("ParamName")
        row.addWidget(title, 1)
        self.dual_switch = ToggleSwitch()
        self.dual_switch.setToolTip(DUAL_VIGILANCE_TIP)
        row.addWidget(self.dual_switch)
        self.body.addWidget(dual_row)
        self.body.addSpacing(2)

        self.form = ParameterForm()
        holder = QWidget()
        holder.setObjectName("FormHolder")
        holder_layout = QVBoxLayout(holder)
        holder_layout.setContentsMargins(2, 4, 8, 4)
        holder_layout.addWidget(self.form)
        holder_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setObjectName("FormScroll")
        self.body.addWidget(scroll, 1)

        self.tabs.changed.connect(self._on_family)
        self.dual_switch.toggled.connect(self.dual_vigilance_toggled)
        self.form.values_changed.connect(self.parameters_changed)
        self.defaults_btn.clicked.connect(self._restore_defaults)
        self.help_btn.clicked.connect(self.help_requested)

    def update_view(self, view: ExecutionView) -> None:
        adapter = view.algorithm
        if adapter is not self._adapter:
            self._adapter = adapter
            self.tabs.set_current(adapter.family)
            self.dual_switch.blockSignals(True)
            self.dual_switch.setChecked(adapter.dual)
            self.dual_switch.blockSignals(False)
            self.dual_switch.setEnabled(self._partner(adapter, not adapter.dual) is not None)
        self.form.set_adapter(adapter, view.unbounded)
        shown = {k: v for k, v in view.parameter_values.items() if k in self.form.values()}
        if self.form.values() != shown:
            self.form.set_values(shown)

    def _partner(self, adapter: AlgorithmAdapter, dual: bool) -> Optional[AlgorithmAdapter]:
        return next((a for a in self._algorithms if a.family == adapter.family and a.dual == dual), None)

    def _on_family(self, family: str) -> None:
        dual = self._adapter.dual if self._adapter is not None else False
        candidates = [a for a in self._algorithms if a.family == family]
        target = next((a for a in candidates if a.dual == dual), candidates[0])
        self.algorithm_selected.emit(target.key)

    def _restore_defaults(self) -> None:
        if self._adapter is not None:
            self.parameters_changed.emit(self._adapter.default_values())
