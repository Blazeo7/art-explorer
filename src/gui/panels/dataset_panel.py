from __future__ import annotations

from typing import Dict, Optional

from PyQt6.QtCore import QEvent, QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSlider,
    QSpinBox,
    QToolButton,
)

from gui.dialogs.dataset_dialog import DatasetGeneratorDialog
from gui.models import Dataset, ExecutionView
from gui.panels.base_panel import BasePanel
from gui.inspection import summarize_category, summarize_point
from gui.visualization.dataset_plot import ADD, INSPECT, REMOVE, DatasetPlot
from gui.widgets.class_picker import ClassPicker
from gui.widgets.execution_bar import ExecutionBar, tool_button
from gui.widgets.icons import set_icon
from gui.widgets.inspector_card import InspectorCard

_MODE_HINTS = {
    INSPECT: "Click a point or category to inspect it  ·  right-drag from a category to probe its choice "
             "and match",
    ADD: "Click anywhere to add a point; it is presented after the existing ones",
    "add_class": "Click anywhere to add a point of the chosen class (? = a test point without a class)",
    REMOVE: "Click a point to remove it; the network re-learns without it",
}


def _text_button(icon_name: str, text: str, role: str, tooltip: str, checkable: bool = False) -> QToolButton:
    """Labelled chip; `role` picks the icon colour (and the checked accent) from the active theme."""
    button = QToolButton()
    set_icon(button, icon_name, role)
    button.setIconSize(QSize(18, 18))
    button.setText(text)
    button.setToolTip(tooltip)
    button.setCheckable(checkable)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setObjectName("ToolChip")
    button.setProperty("accent", role)  # checked colour comes from the theme's QSS
    return button


def _separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setObjectName("Separator")
    return line


class DatasetPanel(BasePanel):
    """The main stage: dataset tools, simulation controls, the plot and the history timeline."""

    dataset_loaded = pyqtSignal(object)
    clear_requested = pyqtSignal()
    add_requested = pyqtSignal(float, float)
    remove_requested = pyqtSignal(int)
    sample_selected = pyqtSignal(object)
    category_selected = pyqtSignal(object)
    regions_toggled = pyqtSignal(bool)
    seek_requested = pyqtSignal(int)
    expanded_changed = pyqtSignal(bool)
    unbounded_toggled = pyqtSignal(bool)
    region_view_changed = pyqtSignal(float, float, float, float)
    replay_requested = pyqtSignal(int)
    decision_requested = pyqtSignal(int)
    creation_requested = pyqtSignal(int)
    decide_now_requested = pyqtSignal(int)
    probe_requested = pyqtSignal(int, object)  # category id, input point
    add_label_changed = pyqtSignal(object)  # class of added points, or None

    def __init__(self, parent=None) -> None:
        super().__init__("", parent)
        self._dims: Optional[int] = None

        tools = QHBoxLayout()
        tools.setSpacing(4)
        self.load_btn = _text_button("folder", "Load", "load", "Load a dataset from CSV / TXT / NPY (Ctrl+O)")
        self.generate_btn = _text_button("sparkle", "Generate", "generate", "Generate a dataset with classes: blobs, moons, rings or a checkerboard (Ctrl+G)")
        self.clear_btn = _text_button("trash", "Clear", "neutral", "Start from an empty canvas")
        for button in (self.load_btn, self.generate_btn, self.clear_btn):
            tools.addWidget(button)
        tools.addSpacing(6)
        tools.addWidget(_separator())
        tools.addSpacing(6)

        self.mode_buttons: Dict[str, QToolButton] = {
            INSPECT: _text_button("pointer", "Inspect", "inspect", "Select points and categories (1)", True),
            ADD: _text_button("add", "Add", "add", "Click on the plot to add points (2)", True),
            REMOVE: _text_button("remove", "Remove", "remove", "Click on points to remove them (3)", True),
        }
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for mode, button in self.mode_buttons.items():
            self.mode_group.addButton(button)
            tools.addWidget(button)
            button.clicked.connect(lambda _c=False, m=mode: self.set_mode(m))
        self.mode_buttons[INSPECT].setChecked(True)
        tools.addSpacing(6)
        tools.addWidget(_separator())
        tools.addSpacing(6)

        self.regions_btn = _text_button("regions", "Regions", "regions",
                                        "Colour the plane by the category each location would join (R)", True)
        tools.addWidget(self.regions_btn)
        self.unbounded_btn = _text_button(
            "unbounded", "Unbounded", "unbounded",
            "Off: points live in the unit box [0, 1].\nOn: raw coordinates without limits; Fuzzy ART variants "
            "squash them with a sigmoid (U)", True)
        tools.addWidget(self.unbounded_btn)
        self.fit_btn = tool_button("fit", "Fit the view", "neutral", 18)
        tools.addWidget(self.fit_btn)
        self.expand_btn = tool_button("expand", "", "neutral", 18)
        self.expand_btn.setCheckable(True)
        tools.addWidget(self.expand_btn)
        tools.addStretch(1)

        self.axis_label = QLabel("Axes")
        self.axis_label.setObjectName("Muted")
        self.x_spin = QSpinBox()
        self.y_spin = QSpinBox()
        for spin in (self.x_spin, self.y_spin):
            spin.setPrefix("x")
            spin.setToolTip("Dimension shown on this axis")
        tools.addWidget(self.axis_label)
        tools.addWidget(self.x_spin)
        tools.addWidget(self.y_spin)
        self.body.addLayout(tools)

        self.execution = ExecutionBar()
        self.body.addWidget(self.execution)

        self.plot = DatasetPlot()
        self.plot.setMinimumHeight(240)
        self.body.addWidget(self.plot, 1)

        # Essentials of the inspected point or category, floating in the plot's top-right corner.
        self.card = InspectorCard(self.plot)
        self.card.hide()
        # Class of the points the add tool creates, floating in the top-left corner (supervised algorithms).
        self.class_picker = ClassPicker(self.plot)
        self.class_picker.hide()
        self.plot.installEventFilter(self)

        timeline = QHBoxLayout()
        history = QLabel("History")
        history.setObjectName("Caption")
        history.setToolTip("Drag to travel through every recorded step")
        timeline.addWidget(history)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setObjectName("Timeline")
        self.timeline.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.timeline.setToolTip("Drag to travel through every recorded step")
        timeline.addWidget(self.timeline, 1)
        self.timeline_label = QLabel("0 / 0")
        self.timeline_label.setObjectName("Muted")
        self.timeline_label.setMinimumWidth(80)
        self.timeline_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        timeline.addWidget(self.timeline_label)
        self.body.addLayout(timeline)

        self.hint = QLabel(_MODE_HINTS[INSPECT])
        self.hint.setObjectName("Hint")
        self.body.addWidget(self.hint)

        self.load_btn.clicked.connect(self.prompt_load)
        self.generate_btn.clicked.connect(self.prompt_generate)
        self.clear_btn.clicked.connect(self.clear_requested)
        self.regions_btn.toggled.connect(self.regions_toggled)
        self.unbounded_btn.clicked.connect(lambda checked: self.unbounded_toggled.emit(checked))
        self.plot.view_rect_changed.connect(self.region_view_changed)
        self.fit_btn.clicked.connect(self.plot.fit)
        self.expand_btn.toggled.connect(self._on_expand_toggled)
        self.card.close_requested.connect(self._deselect)
        self.card.replay_requested.connect(self.replay_requested)
        self.card.decision_requested.connect(self.decision_requested)
        self.card.creation_requested.connect(self.creation_requested)
        self.card.decide_now_requested.connect(self.decide_now_requested)
        self.plot.probe_moved.connect(self.probe_requested)
        self.class_picker.label_chosen.connect(self.add_label_changed)
        self._on_expand_toggled(False)
        self.x_spin.valueChanged.connect(self._axes_changed)
        self.y_spin.valueChanged.connect(self._axes_changed)
        self.timeline.valueChanged.connect(self._timeline_moved)
        self.plot.point_clicked.connect(lambda index: self.sample_selected.emit(index))
        self.plot.category_clicked.connect(self._on_empty_click)
        self.plot.add_requested.connect(self.add_requested)
        self.plot.remove_requested.connect(self.remove_requested)

    # ------------------------------------------------------------------ API

    def set_mode(self, mode: str) -> None:
        button = self.mode_buttons[mode]
        if not button.isEnabled():
            return
        button.setChecked(True)
        self.plot.set_mode(mode)
        self._update_class_picker()

    @property
    def expanded(self) -> bool:
        return self.expand_btn.isChecked()

    def toggle_expanded(self) -> None:
        self.expand_btn.toggle()

    def toggle_unbounded(self) -> None:
        self.unbounded_toggled.emit(not self.unbounded_btn.isChecked())

    def toggle_regions(self) -> None:
        if self.regions_btn.isEnabled():
            self.regions_btn.toggle()

    def prompt_load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load dataset", "", "Datasets (*.csv *.txt *.tsv *.dat *.npy);;All files (*)"
        )
        if not path:
            return
        try:
            dataset = Dataset.from_file(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot load dataset", str(exc))
            return
        if not self.unbounded_btn.isChecked() and not dataset.is_unit_range():
            answer = QMessageBox.question(
                self, "Normalize dataset?",
                "ART needs values in [0, 1].\nScale every feature to [0, 1] (min-max normalization)?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            dataset = dataset.normalized()
        self.dataset_loaded.emit(dataset)

    def prompt_generate(self) -> None:
        dialog = DatasetGeneratorDialog(self)
        if dialog.exec():
            self.dataset_loaded.emit(dialog.dataset())

    def apply_theme(self) -> None:
        self.plot.apply_theme()

    def update_view(self, view: ExecutionView) -> None:
        ds = view.dataset
        if ds.n_dims != self._dims:
            self._configure_axes(ds.n_dims)

        add_btn = self.mode_buttons[ADD]
        add_btn.setEnabled(view.can_add_points)
        add_btn.setToolTip("Click on the plot to add points (2)" if view.can_add_points
                           else "Adding points needs a 2-D dataset")
        if add_btn.isChecked() and not view.can_add_points:
            self.set_mode(INSPECT)
        self.regions_btn.setEnabled(ds.n_dims == 2)
        if self.unbounded_btn.isChecked() != view.unbounded:
            self.unbounded_btn.setChecked(view.unbounded)

        self.execution.update_view(view)
        self.plot.update_view(view)
        self._summary_view = view
        self._update_card()
        self._update_class_picker()

        self.timeline.blockSignals(True)
        self.timeline.setRange(0, view.latest_step)
        self.timeline.setValue(view.position)
        self.timeline.blockSignals(False)
        self.timeline.setEnabled(view.latest_step > 0)
        self.timeline_label.setText(f"{view.position} / {view.latest_step}")

    # ------------------------------------------------------------- internals

    def _configure_axes(self, dims: int) -> None:
        self._dims = dims
        for spin in (self.x_spin, self.y_spin):
            spin.blockSignals(True)
            spin.setRange(1, dims)
        self.x_spin.setValue(1)
        self.y_spin.setValue(min(2, dims))
        for spin in (self.x_spin, self.y_spin):
            spin.blockSignals(False)
        many = dims > 2
        for widget in (self.axis_label, self.x_spin, self.y_spin):
            widget.setVisible(many)
        self.plot.set_axes(self.x_spin.value() - 1, self.y_spin.value() - 1)

    def _on_expand_toggled(self, expanded: bool) -> None:
        set_icon(self.expand_btn, "collapse" if expanded else "expand", "neutral")
        self.expand_btn.setToolTip("Show the event log again (F)" if expanded
                                   else "Enlarge the plot: hide the event log (F)")
        self._update_card()
        self.expanded_changed.emit(expanded)

    def _update_card(self) -> None:
        view = getattr(self, "_summary_view", None)
        point = summarize_point(view) if view is not None else None
        category = summarize_category(view) if view is not None and point is None else None
        if point is not None:
            self.card.set_point(point)
        elif category is not None:
            self.card.set_category(category)
        visible = point is not None or category is not None
        self.card.setVisible(visible)
        if visible:
            self._place_card()
            self.card.raise_()

    def _update_class_picker(self) -> None:
        view = getattr(self, "_summary_view", None)
        adding = self.mode_buttons[ADD].isChecked()
        show = adding and view is not None and view.supervised
        if show:
            self.class_picker.set_classes(view.dataset.classes, view.add_label)
            self._place_class_picker()
            self.class_picker.raise_()
        self.class_picker.setVisible(show)
        mode = next(m for m, b in self.mode_buttons.items() if b.isChecked())
        self.hint.setText(_MODE_HINTS["add_class" if show else mode])

    def _place_class_picker(self) -> None:
        self.class_picker.adjustSize()
        left = int(self.plot.getPlotItem().getAxis("left").width())
        self.class_picker.move(left + 10, 10)

    def _deselect(self) -> None:
        self.sample_selected.emit(None)
        self.category_selected.emit(None)

    def _place_card(self) -> None:
        margin = 10
        self.card.adjustSize()
        self.card.move(self.plot.width() - self.card.width() - margin, margin)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.plot and event.type() == QEvent.Type.Resize:
            if self.card.isVisible():
                self._place_card()
            if self.class_picker.isVisible():
                self._place_class_picker()
        return super().eventFilter(obj, event)

    def _axes_changed(self) -> None:
        self.plot.set_axes(self.x_spin.value() - 1, self.y_spin.value() - 1)

    def _timeline_moved(self, value: int) -> None:
        self.seek_requested.emit(value)

    def _on_empty_click(self, category_id) -> None:
        self.sample_selected.emit(None)
        self.category_selected.emit(category_id)
