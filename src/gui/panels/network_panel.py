from __future__ import annotations

import numpy as np
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QLabel

from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel
from gui.visualization.network_view import NetworkView


class NetworkPanel(BasePanel):
    category_selected = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__("Network", "Input nodes and category nodes", parent)
        self.view = NetworkView()
        self.view.setMinimumHeight(180)
        self.body.addWidget(self.view, 1)

        self.summary_label = QLabel("")
        self.summary_label.setObjectName("PanelSubtitle")
        self.body.addWidget(self.summary_label)

        self.details_label = QLabel("Click a category node to inspect it.")
        self.details_label.setWordWrap(True)
        self.details_label.setObjectName("PanelSubtitle")
        self.body.addWidget(self.details_label)

        self.view.category_selected.connect(self.category_selected)

    def update_view(self, view: ExecutionView) -> None:
        self.view.update_view(view)
        self.summary_label.setText(f"F1: {view.input_size} nodes · F2: {len(view.categories)} committed + 1 uncommitted")
        cat = next((c for c in view.categories if c.id == view.selected_category), None)
        if cat is None:
            self.details_label.setText("Click a category node to inspect it.")
            return
        n_assigned = sum(1 for c in view.assignments.values() if c == cat.id)
        weights = np.array2string(cat.weight, precision=3, max_line_width=90, threshold=16)
        self.details_label.setText(f"Category C{cat.id} (committed) · {n_assigned} samples assigned\nw = {weights}")
