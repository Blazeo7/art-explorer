from __future__ import annotations

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout

from gui.algorithms.base import AlgorithmAdapter

_USAGE_HTML = """
<h3>Using the explorer</h3>
<ul>
<li><b>Play / Step</b> presents the points one by one. Each step is one stage of the algorithm,
shown in the <i>Network</i> panel.</li>
<li><b>Add / Remove</b> tools let you edit the data by clicking on the plot, even mid-run.</li>
<li>An <b>×</b> marks the centre of each category that holds more than one point.</li>
<li><b>Regions</b> colours the plane by the category a new point would join there.</li>
<li><b>History</b> slider and the event log let you travel to any recorded step.</li>
<li><b>Enlarge</b> (F) hides the event log and point details; the selected point's essentials then
appear in a card in the plot's corner.</li>
<li>Select a point and press <b>Replay decision</b> to follow exactly why it got its category.</li>
<li>Changing a parameter re-learns the points processed so far, so you can compare settings directly.</li>
</ul>
<p>Shortcuts: Space play/pause · → step · ← step back · Home start · End run to end ·
1 / 2 / 3 inspect / add / remove · R regions · U unbounded · F enlarge plot ·
T light / dark theme.</p>
"""


class HelpDialog(QDialog):
    def __init__(self, adapter: AlgorithmAdapter, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"How {adapter.name} works")
        self.resize(560, 620)
        layout = QVBoxLayout(self)
        text = QTextBrowser()
        text.setOpenExternalLinks(True)
        text.setHtml(adapter.explanation_html + _USAGE_HTML)
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
