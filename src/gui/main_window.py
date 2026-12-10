from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QMainWindow, QMessageBox, QSplitter, QWidget

from gui.controllers.application_controller import ApplicationController
from gui.dialogs.help_dialog import HelpDialog
from gui.models import Dataset, ExecutionView
from gui.panels.dataset_panel import DatasetPanel
from gui.panels.event_log_panel import EventLogPanel
from gui.panels.network_panel import NetworkPanel
from gui.panels.parameter_panel import ParameterPanel
from gui.theme import apply_theme
from gui.visualization.dataset_plot import ADD, INSPECT, REMOVE
from gui.visualization.palette import theme
from gui.widgets.execution_bar import tool_button
from gui.widgets.icons import refresh_icons, set_icon

APP_NAME = "ART Explorer"


class MainWindow(QMainWindow):
    """Lays out the panels and wires them to the application controller.

    Left column: algorithm parameters above the network. Right: the dataset
    stage (with simulation controls and the in-plot inspector card) above the event log.
    """

    def __init__(self, controller: ApplicationController, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_NAME)
        self.resize(1440, 900)
        self._controller = controller
        self._view: Optional[ExecutionView] = None

        self.parameter_panel = ParameterPanel(controller.algorithms)
        self.network_panel = NetworkPanel()
        self.dataset_panel = DatasetPanel()
        self.log_panel = EventLogPanel()

        self._build_ui()
        self._build_menu()
        self._wire()

        controller.set_delay(self.dataset_panel.execution.delay)
        controller.set_dataset(Dataset.generate_blobs(seed=1))
        self._on_view(controller.view())

    def _build_ui(self) -> None:
        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.parameter_panel)
        left.addWidget(self.network_panel)
        left.setStretchFactor(0, 0)
        left.setStretchFactor(1, 1)
        left.setSizes([400, 560])

        self.details_area = self.log_panel

        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.dataset_panel)
        right.addWidget(self.log_panel)
        right.setStretchFactor(0, 3)
        right.setStretchFactor(1, 1)
        right.setSizes([600, 260])

        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        main.addWidget(right)
        main.setStretchFactor(0, 0)
        main.setStretchFactor(1, 1)
        main.setSizes([470, 970])

        central = QWidget()
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 6, 8, 6)
        root.addWidget(main)
        self.setCentralWidget(central)

    def _action(self, text: str, slot, shortcut: Optional[str] = None) -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(slot)
        self.addAction(action)
        return action

    def _build_menu(self) -> None:
        c, dp = self._controller, self.dataset_panel
        bar = self.menuBar()

        data = bar.addMenu("&Data")
        data.addAction(self._action("&Load dataset…", dp.prompt_load, "Ctrl+O"))
        data.addAction(self._action("&Generate dataset…", dp.prompt_generate, "Ctrl+G"))
        data.addAction(self._action("&Clear (empty canvas)", c.clear_dataset))
        data.addSeparator()
        data.addAction(self._action("&Quit", self.close, "Ctrl+Q"))

        sim = bar.addMenu("&Simulation")
        self.act_play = self._action("&Play / Pause", c.toggle_play, "Space")
        self.act_step = self._action("&Step forward", c.step, "Right")
        self.act_back = self._action("Step &back", c.step_back, "Left")
        self.act_start = self._action("Back to &start", c.reset, "Home")
        self.act_end = self._action("Run to the &end", c.run_to_end, "End")
        for action in (self.act_play, self.act_step, self.act_back, self.act_start, self.act_end):
            sim.addAction(action)

        plot = bar.addMenu("&Plot")
        plot.addAction(self._action("&Inspect points", lambda: dp.set_mode(INSPECT), "1"))
        plot.addAction(self._action("&Add points", lambda: dp.set_mode(ADD), "2"))
        plot.addAction(self._action("&Remove points", lambda: dp.set_mode(REMOVE), "3"))
        plot.addSeparator()
        plot.addAction(self._action("Show category &regions", dp.toggle_regions, "R"))
        plot.addAction(self._action("&Unbounded coordinates (on / off)", dp.toggle_unbounded, "U"))
        plot.addAction(self._action("&Fit view", dp.plot.fit))
        self.act_expand = self._action("&Enlarge plot", dp.toggle_expanded, "F")
        self.act_expand.setCheckable(True)
        plot.addAction(self.act_expand)

        view_menu = bar.addMenu("&View")
        self.act_light = self._action("&Light theme", lambda checked: self.set_theme("light" if checked else "dark"),
                                      "T")
        self.act_light.setCheckable(True)
        self.act_light.setChecked(theme().name == "light")
        view_menu.addAction(self.act_light)

        # Theme switch in the menu bar's corner, always in reach
        self.theme_btn = tool_button("sun", "", "theme", 18)
        self.theme_btn.setObjectName("ThemeButton")
        self.theme_btn.clicked.connect(self.act_light.trigger)
        bar.setCornerWidget(self.theme_btn, Qt.Corner.TopRightCorner)
        self._sync_theme_button()

        help_menu = bar.addMenu("&Help")
        help_menu.addAction(self._action("&How does it work?", self._show_help, "F1"))
        help_menu.addAction(self._action("&About", self._about))

    def _wire(self) -> None:
        c = self._controller
        pp, np_, dp, lp = self.parameter_panel, self.network_panel, self.dataset_panel, self.log_panel

        pp.algorithm_selected.connect(c.set_algorithm)
        pp.mode_selected.connect(c.set_mode)
        pp.parameters_changed.connect(c.set_parameters)
        pp.help_requested.connect(self._show_help)

        np_.category_selected.connect(c.select_category)

        dp.dataset_loaded.connect(c.set_dataset)
        dp.clear_requested.connect(c.clear_dataset)
        dp.add_requested.connect(lambda x, y: c.add_point((x, y)))
        dp.add_label_changed.connect(c.set_add_label)
        dp.remove_requested.connect(c.remove_point)
        dp.sample_selected.connect(c.select_sample)
        dp.category_selected.connect(c.select_category)
        dp.regions_toggled.connect(c.set_show_regions)
        dp.seek_requested.connect(c.seek)
        dp.replay_requested.connect(c.replay_sample)
        dp.decision_requested.connect(c.show_decision)
        dp.creation_requested.connect(c.show_category_creation)
        dp.decide_now_requested.connect(c.decide_now)
        dp.probe_requested.connect(lambda cid, point: dp.plot.show_probe(c.probe(cid, point)))
        dp.expanded_changed.connect(self._on_expanded)
        dp.unbounded_toggled.connect(c.set_unbounded)
        dp.region_view_changed.connect(c.set_region_view)

        ex = dp.execution
        ex.play_clicked.connect(c.toggle_play)
        ex.step_clicked.connect(c.step)
        ex.back_clicked.connect(c.step_back)
        ex.to_end_clicked.connect(c.run_to_end)
        ex.to_start_clicked.connect(c.reset)
        ex.delay_changed.connect(c.set_delay)

        lp.step_requested.connect(c.seek)
        lp.sample_requested.connect(c.select_sample)

        c.view_changed.connect(self._on_view)
        c.notice.connect(lambda msg: self.statusBar().showMessage(msg, 5000))
        c.error_occurred.connect(self._on_error)

    def _on_view(self, view: ExecutionView) -> None:
        self._view = view
        for panel in self._panels():
            panel.update_view(view)
        self.act_play.setEnabled(view.can_play)
        self.act_step.setEnabled(view.can_step)
        self.act_end.setEnabled(view.can_step)
        self.act_back.setEnabled(view.can_back)
        self.act_start.setEnabled(view.can_reset)

    def set_theme(self, name: str) -> None:
        """Switch the colour theme live: restyle the chrome, repaint icons and plots, re-render the view."""
        apply_theme(QApplication.instance(), name)
        self.act_light.blockSignals(True)
        self.act_light.setChecked(theme().name == "light")
        self.act_light.blockSignals(False)
        self._sync_theme_button()
        refresh_icons(self)
        for panel in self._panels():
            panel.apply_theme()
        if self._view is not None:
            self._on_view(self._view)

    def _sync_theme_button(self) -> None:
        light = theme().name == "light"
        set_icon(self.theme_btn, "moon" if light else "sun", "theme")
        self.theme_btn.setToolTip("Switch to the dark theme (T)" if light else "Switch to the light theme (T)")

    def _panels(self):
        return self.parameter_panel, self.network_panel, self.dataset_panel, self.log_panel

    def _on_expanded(self, expanded: bool) -> None:
        """Enlarged plot: the dataset panel takes the whole right column (the event log is hidden)."""
        self.details_area.setVisible(not expanded)
        self.act_expand.blockSignals(True)
        self.act_expand.setChecked(expanded)
        self.act_expand.blockSignals(False)

    def _on_error(self, message: str) -> None:
        QMessageBox.warning(self, APP_NAME, message)

    def _show_help(self) -> None:
        adapter = self._view.algorithm if self._view is not None else self._controller.algorithms[0]
        HelpDialog(adapter, self).exec()

    def _about(self) -> None:
        names = ", ".join(a.name for a in self._controller.algorithms)
        QMessageBox.about(self, f"About {APP_NAME}",
                          f"Interactive Adaptive Resonance Theory explorer.\nAlgorithms: {names}.")

    def closeEvent(self, event) -> None:
        self._controller.pause()
        super().closeEvent(event)
