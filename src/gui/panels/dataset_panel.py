from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSpinBox

from gui.dialogs.dataset_dialog import DatasetGeneratorDialog
from gui.models import Dataset, ExecutionView
from gui.panels.base_panel import BasePanel
from gui.visualization.dataset_plot import DatasetPlot


class DatasetPanel(BasePanel):
    dataset_loaded = pyqtSignal(object)
    sample_selected = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__("Dataset", "Input samples and category assignments", parent)
        self._dataset_ref: Optional[Dataset] = None

        bar = QHBoxLayout()
        self.load_btn = QPushButton("Load…")
        self.generate_btn = QPushButton("Generate…")
        bar.addWidget(self.load_btn)
        bar.addWidget(self.generate_btn)
        bar.addStretch(1)
        bar.addWidget(QLabel("X"))
        self.x_spin = QSpinBox()
        bar.addWidget(self.x_spin)
        bar.addWidget(QLabel("Y"))
        self.y_spin = QSpinBox()
        bar.addWidget(self.y_spin)
        self.body.addLayout(bar)

        self.info_label = QLabel("No dataset")
        self.info_label.setObjectName("PanelSubtitle")
        self.body.addWidget(self.info_label)

        self.plot = DatasetPlot()
        self.plot.setMinimumHeight(180)
        self.body.addWidget(self.plot, 1)

        legend = QLabel("○ unprocessed   ● assigned to category (colour)   ◯ current input   ▢ selected")
        legend.setObjectName("PanelSubtitle")
        self.body.addWidget(legend)

        self.load_btn.clicked.connect(self.prompt_load)
        self.generate_btn.clicked.connect(self.prompt_generate)
        self.x_spin.valueChanged.connect(self._axes_changed)
        self.y_spin.valueChanged.connect(self._axes_changed)
        self.plot.sample_clicked.connect(self.sample_selected)

    def prompt_load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load dataset", "", "Datasets (*.csv *.txt *.tsv *.dat *.npy);;All files (*)")
        if not path:
            return
        try:
            dataset = Dataset.from_file(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Cannot load dataset", str(exc))
            return
        if not dataset.is_unit_range():
            answer = QMessageBox.question(self, "Normalize dataset?", "Fuzzy ART requires values in [0, 1].\nApply min-max normalization per feature?")
            if answer != QMessageBox.StandardButton.Yes:
                return
            dataset = dataset.normalized()
        self.dataset_loaded.emit(dataset)

    def prompt_generate(self) -> None:
        dialog = DatasetGeneratorDialog(self)
        if dialog.exec():
            self.dataset_loaded.emit(dialog.dataset())

    def update_view(self, view: ExecutionView) -> None:
        ds = view.dataset
        if ds is not self._dataset_ref:
            self._dataset_ref = ds
            self._configure_for(ds)
        if ds is None:
            self.info_label.setText("No dataset — load or generate one.")
        else:
            self.info_label.setText(f"{ds.name} · {ds.n_samples} samples · {ds.n_dims} dimensions · processed {len(view.assignments)} / {ds.n_samples}")
        for w in (self.load_btn, self.generate_btn):
            w.setEnabled(view.config_editable)
        self.plot.update_view(view)

    def _configure_for(self, ds: Optional[Dataset]) -> None:
        dims = ds.n_dims if ds else 1
        for spin in (self.x_spin, self.y_spin):
            spin.blockSignals(True)
            spin.setRange(1, dims)
        self.x_spin.setValue(1)
        self.y_spin.setValue(min(2, dims))
        self.x_spin.setEnabled(dims > 2)
        self.y_spin.setEnabled(dims > 2)
        for spin in (self.x_spin, self.y_spin):
            spin.blockSignals(False)
        self.plot.set_axes(self.x_spin.value() - 1, self.y_spin.value() - 1)
        self.plot.set_dataset(ds)

    def _axes_changed(self) -> None:
        self.plot.set_axes(self.x_spin.value() - 1, self.y_spin.value() - 1)
