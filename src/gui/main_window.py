from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QSplitter, QVBoxLayout, QWidget

from art.algorithms.fuzzy_art import FuzzyARTParameters
from gui.controllers.application_controller import ApplicationController
from gui.dialogs.parameter_dialog import ParameterDialog
from gui.models import Dataset, ExecutionView
from gui.panels.dataset_panel import DatasetPanel
from gui.panels.execution_panel import ExecutionPanel
from gui.panels.information_panel import InformationPanel
from gui.panels.network_panel import NetworkPanel
from gui.panels.parameter_panel import ParameterPanel

_BADGES = {
    "Ready": ("#12301a", "#3ddc84"), "Running": ("#10263d", "#6ab0ff"),
    "Stepping": ("#10263d", "#6ab0ff"), "Paused": ("#3a2e10", "#ffc857"),
    "Completed": ("#2a1a3d", "#c9a0ff"),
}


class MainWindow(QMainWindow):
    """Combines the panels and wires them to the application controller."""

    def __init__(self, controller: ApplicationController, parameter_panel: Optional[ParameterPanel] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ART Classifier")
        self.resize(1280, 860)
        self._controller = controller

        self.parameter_panel = parameter_panel or ParameterPanel()
        self.execution_panel = ExecutionPanel()
        self.dataset_panel = DatasetPanel()
        self.network_panel = NetworkPanel()
        self.information_panel = InformationPanel()

        self._build_ui()
        self._build_menu()
        self._wire()

        controller.set_delay(self.execution_panel.delay)
        controller.set_dataset(Dataset.generate_blobs(seed=1))
        self._on_view(controller.view())

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)

        header = QHBoxLayout()
        title = QLabel("ART Classifier")
        title.setObjectName("AppTitle")
        self.badge = QLabel("Ready")
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self.badge)
        root.addLayout(header)

        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self.parameter_panel)
        top.addWidget(self.execution_panel)
        middle = QSplitter(Qt.Orientation.Horizontal)
        middle.addWidget(self.dataset_panel)
        middle.addWidget(self.network_panel)
        vertical = QSplitter(Qt.Orientation.Vertical)
        vertical.addWidget(top)
        vertical.addWidget(middle)
        vertical.addWidget(self.information_panel)
        vertical.setStretchFactor(0, 0)
        vertical.setStretchFactor(1, 3)
        vertical.setStretchFactor(2, 2)
        vertical.setSizes([190, 430, 240])
        root.addWidget(vertical, 1)
        self.setCentralWidget(central)

    def _action(self, text: str, slot, shortcut: Optional[str] = None) -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(slot)
        return action

    def _build_menu(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")
        self.act_load = self._action("&Load dataset…", self.dataset_panel.prompt_load, "Ctrl+O")
        self.act_generate = self._action("&Generate dataset…", self.dataset_panel.prompt_generate, "Ctrl+G")
        file_menu.addAction(self.act_load)
        file_menu.addAction(self.act_generate)
        file_menu.addSeparator()
        file_menu.addAction(self._action("&Quit", self.close, "Ctrl+Q"))

        param_menu = bar.addMenu("&Parameters")
        self.act_params = self._action("&Edit parameters…", self._edit_parameters, "Ctrl+P")
        param_menu.addAction(self.act_params)

        exec_menu = bar.addMenu("&Execution")
        self.act_start = self._action("&Start / Resume", self._on_start, "F5")
        self.act_step = self._action("S&tep", self._on_step, "F10")
        self.act_back = self._action("Step &back", self._controller.step_back, "Shift+F10")
        self.act_pause = self._action("&Pause", self._controller.pause, "F6")
        self.act_run = self._action("&Run to completion", self._on_run, "F8")
        self.act_reset = self._action("R&eset", self._controller.reset, "Ctrl+R")
        for act in (self.act_start, self.act_step, self.act_back, self.act_pause, self.act_run, self.act_reset):
            exec_menu.addAction(act)

        help_menu = bar.addMenu("&Help")
        help_menu.addAction(self._action("&About", self._about))

    def _wire(self) -> None:
        c = self._controller
        ex = self.execution_panel
        self.parameter_panel.parameters_applied.connect(lambda p: c.apply_parameters(p))
        self.dataset_panel.dataset_loaded.connect(c.set_dataset)
        self.dataset_panel.sample_selected.connect(c.select_sample)
        self.network_panel.category_selected.connect(c.select_category)

        ex.start_clicked.connect(self._on_start)
        ex.step_clicked.connect(self._on_step)
        ex.back_clicked.connect(c.step_back)
        ex.pause_clicked.connect(c.pause)
        ex.run_clicked.connect(self._on_run)
        ex.reset_clicked.connect(c.reset)
        ex.delay_changed.connect(c.set_delay)

        c.view_changed.connect(self._on_view)
        c.events_logged.connect(self.information_panel.append_events)
        c.event_reverted.connect(self.information_panel.remove_last_event)
        c.log_cleared.connect(self.information_panel.clear)
        c.notice.connect(lambda msg: self.statusBar().showMessage(msg, 4000))
        c.error_occurred.connect(self._on_error)

    def _prepare(self) -> bool:
        if self._controller.view().config_editable:
            params = self.parameter_panel.build_parameters()
            if params is None:
                return False
            return self._controller.apply_parameters(params, silent=True)
        return True

    def _on_start(self) -> None:
        if self._prepare():
            self._controller.start()

    def _on_step(self) -> None:
        if self._prepare():
            self._controller.step()

    def _on_run(self) -> None:
        if self._prepare():
            self._controller.run_to_completion()

    def _edit_parameters(self) -> None:
        if not self._controller.view().config_editable:
            QMessageBox.warning(self, "ART Classifier", "Parameters cannot be changed during execution. Reset first.")
            return
        initial = self.parameter_panel.try_parameters() or FuzzyARTParameters()
        dialog = ParameterDialog(initial, self)
        if dialog.exec():
            params = dialog.parameters()
            self.parameter_panel.set_parameters(params)
            self._controller.apply_parameters(params)

    def _on_view(self, view: ExecutionView) -> None:
        self.parameter_panel.update_view(view)
        self.execution_panel.update_view(view)
        self.dataset_panel.update_view(view)
        self.network_panel.update_view(view)
        self.information_panel.update_view(view)
        bg, fg = _BADGES.get(view.status, _BADGES["Ready"])
        self.badge.setText(view.status)
        self.badge.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:9px; padding:3px 12px; font-weight:600;")
        self.act_start.setEnabled(view.can_start)
        self.act_step.setEnabled(view.can_step)
        self.act_back.setEnabled(view.can_back)
        self.act_pause.setEnabled(view.can_pause)
        self.act_run.setEnabled(view.can_run)
        self.act_reset.setEnabled(view.can_reset)
        self.act_load.setEnabled(view.config_editable)
        self.act_generate.setEnabled(view.config_editable)
        self.act_params.setEnabled(view.config_editable)

    def _on_error(self, message: str) -> None:
        QMessageBox.warning(self, "ART Classifier", message)

    def _about(self) -> None:
        QMessageBox.about(self, "About ART Classifier", "Interactive Adaptive Resonance Theory visualizer.\nCurrently supports Fuzzy ART.")

    def closeEvent(self, event) -> None:
        self._controller.pause()
        super().closeEvent(event)
