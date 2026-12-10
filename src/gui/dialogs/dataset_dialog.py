from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QVBoxLayout,
)

from gui.models import SHAPES, Dataset

_SHAPE_TIPS = {
    "blobs": "Round clusters, one class each, in any number of dimensions",
    "moons": "Two interleaving half circles: one class each, not separable by a straight line",
    "rings": "Concentric rings, one class each: every class surrounds the previous one",
    "checkerboard": "A board of two alternating classes; 2 × 2 is the XOR problem",
}


class DatasetGeneratorDialog(QDialog):
    """Generates a labeled test dataset in [0, 1]^d (the labels are the classes ARTMAP learns)."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate dataset")
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.shape = QComboBox()
        for key, label in SHAPES.items():
            self.shape.addItem(label, key)
            self.shape.setItemData(self.shape.count() - 1, _SHAPE_TIPS[key], Qt.ItemDataRole.ToolTipRole)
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
        self.spread.setRange(0.0, 0.3)
        self.spread.setSingleStep(0.01)
        self.spread.setValue(0.05)
        self.spread.setToolTip("Noise added to every point (standard deviation)")
        self.random_seed = QCheckBox("Random seed")
        self.random_seed.setChecked(True)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setEnabled(False)
        self.shuffle = QCheckBox("Shuffle samples")
        self.shuffle.setChecked(True)
        self.random_seed.toggled.connect(lambda on: self.seed.setEnabled(not on))

        form.addRow("Shape", self.shape)
        form.addRow("Clusters", self.clusters)
        form.addRow("Samples per class", self.per_cluster)
        form.addRow("Dimensions", self.dims)
        form.addRow("Spread (σ)", self.spread)
        form.addRow("", self.random_seed)
        form.addRow("Seed", self.seed)
        form.addRow("", self.shuffle)
        layout.addLayout(form)
        self._form = form

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.shape.currentIndexChanged.connect(self._shape_changed)
        self._shape_changed()

    def _shape_changed(self) -> None:
        shape = self.shape.currentData()
        self.shape.setToolTip(_SHAPE_TIPS[shape])
        caption = {"blobs": "Clusters", "rings": "Rings", "checkerboard": "Tiles per side"}.get(shape)
        self.clusters.setEnabled(caption is not None)
        self._form.labelForField(self.clusters).setText(caption or "Classes")
        self.clusters.setMinimum(2 if shape == "checkerboard" else 1)
        if shape == "moons":
            self.clusters.setValue(2)
        self.dims.setEnabled(shape == "blobs")
        if shape != "blobs":
            self.dims.setValue(2)

    def dataset(self) -> Dataset:
        return Dataset.generate(
            shape=self.shape.currentData(),
            n_clusters=self.clusters.value(), per_cluster=self.per_cluster.value(),
            n_dims=self.dims.value(), spread=self.spread.value(),
            seed=None if self.random_seed.isChecked() else self.seed.value(),
            shuffle=self.shuffle.isChecked(),
        )
