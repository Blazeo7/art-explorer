from __future__ import annotations

from typing import List, Tuple

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QFormLayout, QLabel, QListWidget, QListWidgetItem, QPlainTextEdit, QSplitter, QVBoxLayout, QWidget

from art.execution.events import Event
from gui.models import ExecutionView
from gui.panels.base_panel import BasePanel

_COLORS = {
    "CHOICE_CALCULATED": "#8ab4f8", "CATEGORY_SELECTED": "#ffd54a",
    "VIGILANCE_TESTED": "#f1a14e", "CATEGORY_REJECTED": "#ff6b6b",
    "RESONANCE": "#3ddc84", "WEIGHTS_UPDATED": "#5fd38d",
    "CATEGORY_CREATED": "#c98bdb",
}


def _f(value) -> str:
    return f"{float(value):.4f}"


def _vec(values, limit: int = 8) -> str:
    values = list(values)
    shown = ", ".join(f"{float(v):.3f}" for v in values[:limit])
    return f"[{shown}{', …' if len(values) > limit else ''}]"


def describe_event(event: Event) -> str:
    t, c, d = event.type_name, event.category_id, event.data
    try:
        if t == "CHOICE_CALCULATED":
            choices = d.get("choices", {})
            if not choices:
                return "Choice values: no committed categories yet"
            items = list(choices.items())
            text = ", ".join(f"T[C{k}]={_f(v)}" for k, v in items[:6])
            return f"Choice values: {text}{', …' if len(items) > 6 else ''}"
        if t == "CATEGORY_SELECTED":
            return f"C{c} selected as candidate (T = {_f(d['choice_value'])})"
        if t == "VIGILANCE_TESTED":
            passed = d["passed"]
            op = "≥" if passed else "<"
            return f"Vigilance test on C{c}: match {_f(d['match_value'])} {op} ρ {_f(d['vigilance'])} → {'PASSED' if passed else 'FAILED'}"
        if t == "CATEGORY_REJECTED":
            return f"C{c} rejected (match {_f(d['match_value'])} < ρ {_f(d['vigilance'])}); remaining candidates: {d.get('remaining_candidates', [])}"
        if t == "RESONANCE":
            return f"Resonance with C{c} (match {_f(d['match_value'])})"
        if t == "WEIGHTS_UPDATED":
            return f"Weights of C{c} updated (β = {d['beta']}): {_vec(d['old_weight'])} → {_vec(d['new_weight'])}"
        if t == "CATEGORY_CREATED":
            return f"New category C{c} created with weights {_vec(d['weight'])}"
    except (KeyError, TypeError, ValueError):
        pass
    extra = ", ".join(f"{k}={v}" for k, v in d.items())
    return f"{t}" + (f" (C{c})" if c is not None else "") + (f": {extra}" if extra else "")


class InformationPanel(BasePanel):
    def __init__(self, parent=None) -> None:
        super().__init__("Information / Event Log", "Current input, selected category, match value, vigilance result and execution status", parent)
        self._rows: List[Tuple[str, int]] = []
        self._dataset = None

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        self.status_label = QLabel("Ready")
        self.input_label = QLabel("–")
        self.category_label = QLabel("–")
        self.match_label = QLabel("–")
        self.vigilance_label = QLabel("–")
        for lab in (self.input_label, self.vigilance_label):
            lab.setWordWrap(True)
        form.addRow("Status", self.status_label)
        form.addRow("Current input", self.input_label)
        form.addRow("Selected category", self.category_label)
        form.addRow("Match value", self.match_label)
        form.addRow("Vigilance", self.vigilance_label)
        left_layout.addLayout(form)
        self.selection_text = QPlainTextEdit()
        self.selection_text.setReadOnly(True)
        self.selection_text.setPlaceholderText("Select a sample or category to inspect it.")
        self.selection_text.setMaximumHeight(110)
        left_layout.addWidget(self.selection_text)
        left_layout.addStretch(1)

        self.log = QListWidget()
        self.log.setAlternatingRowColors(False)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(self.log)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 700])
        self.body.addWidget(splitter, 1)

    def clear(self) -> None:
        self.log.clear()
        self._rows.clear()

    def append_events(self, events: List[Event]) -> None:
        for e in events:
            if not self._rows or self._rows[-1][1] != e.input_index:
                self._add_row(self._header_text(e.input_index), "#ffffff", "header", e.input_index, bold=True)
            text = f"[{e.step:>4}]  {describe_event(e)}"
            self._add_row(text, _COLORS.get(e.type_name, "#cfcfcf"), "event", e.input_index)
        self.log.scrollToBottom()

    def remove_last_event(self, _event: Event = None) -> None:
        if not self._rows:
            return
        self.log.takeItem(self.log.count() - 1)
        self._rows.pop()
        if self._rows and self._rows[-1][0] == "header":
            self.log.takeItem(self.log.count() - 1)
            self._rows.pop()
        self.log.scrollToBottom()

    def _header_text(self, input_index: int) -> str:
        ds = self._dataset
        if ds is not None and 0 <= input_index < ds.n_samples:
            return f"▶ Input #{input_index + 1} presented: {_vec(ds.data[input_index])}"
        return f"▶ Input #{input_index + 1} presented"

    def _add_row(self, text: str, color: str, kind: str, input_index: int, bold: bool = False) -> None:
        item = QListWidgetItem(text)
        item.setForeground(QColor(color))
        if bold:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        self.log.addItem(item)
        self._rows.append((kind, input_index))

    def update_view(self, view: ExecutionView) -> None:
        self._dataset = view.dataset
        ds = view.dataset
        self.status_label.setText(f"{view.status} (step {view.step_number})")
        if view.current_input is not None and ds is not None and view.current_input < ds.n_samples:
            self.input_label.setText(f"#{view.current_input + 1}  {_vec(ds.data[view.current_input])}")
        else:
            self.input_label.setText("–")
        event = view.last_event
        self.category_label.setText(f"C{event.category_id}" if event is not None and event.category_id is not None else "–")
        self.match_label.setText(_f(view.last_match) if view.last_match is not None else "–")
        if view.last_passed is None:
            self.vigilance_label.setText("–")
        else:
            text = "PASSED" if view.last_passed else "FAILED"
            if view.last_match is not None and view.last_vigilance is not None:
                op = "≥" if view.last_passed else "<"
                text += f" ({_f(view.last_match)} {op} ρ {_f(view.last_vigilance)})"
            self.vigilance_label.setText(text)

        lines: List[str] = []
        if view.selected_sample is not None and ds is not None and view.selected_sample < ds.n_samples:
            i = view.selected_sample
            assigned = view.assignments.get(i)
            lines.append(f"Sample #{i + 1}: {_vec(ds.data[i], 6)}")
            lines.append(f"  → {'category C%d' % assigned if assigned is not None else 'not processed yet'}")
        cat = next((c for c in view.categories if c.id == view.selected_category), None)
        if cat is not None:
            n = sum(1 for c in view.assignments.values() if c == cat.id)
            weights = np.array2string(cat.weight, precision=3, max_line_width=60, threshold=16)
            lines.append(f"Category C{cat.id}: {n} samples")
            lines.append(f"  w = {weights}")
        self.selection_text.setPlainText("\n".join(lines))
