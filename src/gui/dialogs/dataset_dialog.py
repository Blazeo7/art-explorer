from __future__ import annotations

from PyQt6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QSpinBox, QVBoxLayout

from gui.models import Dataset


class DatasetGeneratorDialog(QDialog):
    """Generates a simple clustered test dataset in [0, 1]^d."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate dataset")
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.clusters = QSpinBox()
        self.clusters.setRange(1, 12)
        self.clusters.setValue(3)
        self.per_cluster = QSpinBox()
        self.per_cluster.setRange(1, 2000)
        self.per_cluster.setValue(20)
        self.dims = QSpinBox()
        self.dims.setRange(1, 8)
        self.dims.setValue(2)
        self.spread = QDoubleSpinBox()
        self.spread.setDecimals(3)
        self.spread.setRange(0.001, 0.3)
        self.spread.setSingleStep(0.01)
        self.spread.setValue(0.05)
        self.random_seed = QCheckBox("Random seed")
        self.random_seed.setChecked(True)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setEnabled(False)
        self.shuffle = QCheckBox("Shuffle samples")
        self.shuffle.setChecked(True)
        self.random_seed.toggled.connect(lambda on: self.seed.setEnabled(not on))

        form.addRow("Clusters", self.clusters)
        form.addRow("Samples per cluster", self.per_cluster)
        form.addRow("Dimensions", self.dims)
        form.addRow("Spread (σ)", self.spread)
        form.addRow("", self.random_seed)
        form.addRow("Seed", self.seed)
        form.addRow("", self.shuffle)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def dataset(self) -> Dataset:
        return Dataset.generate_blobs(
            n_clusters=self.clusters.value(), per_cluster=self.per_cluster.value(),
            n_dims=self.dims.value(), spread=self.spread.value(),
            seed=None if self.random_seed.isChecked() else self.seed.value(),
            shuffle=self.shuffle.isChecked(),
        )
