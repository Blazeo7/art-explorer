from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFormLayout, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox

from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel


class ExecutionPanel(BasePanel):
    start_clicked = pyqtSignal()
    step_clicked = pyqtSignal()
    back_clicked = pyqtSignal()
    pause_clicked = pyqtSignal()
    run_clicked = pyqtSignal()
    reset_clicked = pyqtSignal()
    delay_changed = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__("Execution", "Start · Step · Pause · Reset", parent)
        grid = QGridLayout()
        self.start_btn = QPushButton("Start")
        self.step_btn = QPushButton("Step")
        self.back_btn = QPushButton("Step back")
        self.pause_btn = QPushButton("Pause")
        self.run_btn = QPushButton("Run to completion")
        self.reset_btn = QPushButton("Reset")
        grid.addWidget(self.start_btn, 0, 0)
        grid.addWidget(self.step_btn, 0, 1)
        grid.addWidget(self.back_btn, 0, 2)
        grid.addWidget(self.pause_btn, 1, 0)
        grid.addWidget(self.run_btn, 1, 1)
        grid.addWidget(self.reset_btn, 1, 2)
        self.body.addLayout(grid)

        delay_row = QHBoxLayout()
        delay_row.addWidget(QLabel("Delay between steps (ms)"))
        self.delay_spin = QSpinBox()
        self.delay_spin.setRange(0, 5000)
        self.delay_spin.setSingleStep(50)
        self.delay_spin.setValue(200)
        delay_row.addWidget(self.delay_spin)
        delay_row.addStretch(1)
        self.body.addLayout(delay_row)

        form = QFormLayout()
        self.status_label = QLabel("Ready")
        self.input_label = QLabel("–")
        self.step_label = QLabel("0")
        self.category_label = QLabel("0")
        form.addRow("Status", self.status_label)
        form.addRow("Current input", self.input_label)
        form.addRow("Step number", self.step_label)
        form.addRow("Categories", self.category_label)
        self.body.addLayout(form)
        self.body.addStretch(1)

        self.start_btn.clicked.connect(self.start_clicked)
        self.step_btn.clicked.connect(self.step_clicked)
        self.back_btn.clicked.connect(self.back_clicked)
        self.pause_btn.clicked.connect(self.pause_clicked)
        self.run_btn.clicked.connect(self.run_clicked)
        self.reset_btn.clicked.connect(self.reset_clicked)
        self.delay_spin.valueChanged.connect(self.delay_changed)

    @property
    def delay(self) -> int:
        return self.delay_spin.value()

    def update_view(self, view: ExecutionView) -> None:
        self.start_btn.setText("Resume" if view.step_number > 0 else "Start")
        self.start_btn.setEnabled(view.can_start)
        self.step_btn.setEnabled(view.can_step)
        self.back_btn.setEnabled(view.can_back)
        self.pause_btn.setEnabled(view.can_pause)
        self.run_btn.setEnabled(view.can_run)
        self.reset_btn.setEnabled(view.can_reset)
        self.status_label.setText(view.status)
        self.input_label.setText("– / %d" % view.n_inputs if view.current_input is None else f"{view.current_input + 1} / {view.n_inputs}")
        self.step_label.setText(str(view.step_number))
        self.category_label.setText(str(len(view.categories)))
