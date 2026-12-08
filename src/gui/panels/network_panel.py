from __future__ import annotations

from html import escape

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QLabel

from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel
from gui.visualization.network_view import NetworkView
from gui.visualization.palette import category_hex, theme
from gui.widgets.phase_strip import PhaseStrip


class NetworkPanel(BasePanel):
    """Algorithm stage, the network itself and a plain-language note on the last step."""

    category_selected = pyqtSignal(object)  # category id or None

    def __init__(self, parent=None) -> None:
        super().__init__("Network", parent)
        self.phases = PhaseStrip()
        self.body.addWidget(self.phases)

        self.now_label = QLabel("")
        self.now_label.setObjectName("NowLabel")
        self.now_label.setWordWrap(True)
        self.now_label.setMinimumHeight(36)
        self.body.addWidget(self.now_label)

        self.view = NetworkView()
        self.view.setMinimumHeight(240)
        self.body.addWidget(self.view, 1)

        self.details_label = QLabel("")
        self.details_label.setObjectName("Hint")
        self.details_label.setWordWrap(True)
        self.body.addWidget(self.details_label)

        self.view.category_clicked.connect(self.category_selected)

    def apply_theme(self) -> None:
        self.view.apply_theme()
        self.phases.update()

    def update_view(self, view: ExecutionView) -> None:
        adapter = view.algorithm
        self.phases.set_phases(adapter.phases)
        event = view.last_event
        self.phases.set_current(adapter.event_phase(event) if event is not None else None)

        if event is None:
            text = "Press <b>Play</b> or <b>Step</b> to present the points one by one." if view.n_inputs else \
                "Add or generate some points to start."
        else:
            tones = theme().tones
            color = tones.get(adapter.event_tone(event), tones["neutral"])
            text = (f"<span style='color:{theme().muted}'>Point #{event.input_index + 1}:</span> "
                    f"<span style='color:{color}'>{escape(adapter.describe_event(event))}</span>")
        self.now_label.setText(text)
        self.now_label.setToolTip(adapter.event_details(event) if event is not None else "")

        self.view.update_view(view)

        cat = next((c for c in view.categories if c.id == view.selected_category), None)
        if cat is None:
            n = len(view.categories)
            noun = "category" if n == 1 else "categories"
            self.details_label.setText(f"{n} {noun} · click one to see only its connections" if n else "")
        else:
            desc = adapter.describe_category(cat, view.dataset.n_dims)
            color = category_hex(view.color_index(cat.id))
            self.details_label.setText(f"<span style='color:{color}'>■</span> {desc}")
