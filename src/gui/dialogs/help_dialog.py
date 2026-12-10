from __future__ import annotations

from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout

from gui.algorithms.base import AlgorithmAdapter

_USAGE_HTML = """
<h3>Using the explorer</h3>
<ul>
<li><b>Fuzzy / Hypersphere / Gaussian</b> tabs pick the kind of category; <b>ART / Dual / ARTMAP</b> pick the
mode. <i>Dual</i> adds the lower vigilance ρ<sub>lb</sub> that chains categories into clusters; <i>ARTMAP</i>
learns from the points' classes.</li>
<li><b>Generate</b> makes blobs, two moons, rings or a checkerboard; every point gets a class. In ARTMAP mode
the <b>Add</b> tool shows class chips: pick the class of new points, or <b>?</b> for a test point that is
only classified.</li>
<li><b>Play / Step</b> presents the points one by one (speed ×1 – ×16). Each step is one stage of the
algorithm, shown in the <i>Network</i> panel.</li>
<li><b>Add / Remove</b> tools let you edit the data by clicking on the plot, even mid-run.</li>
<li>An <b>×</b> marks the centre of each category that holds more than one point.</li>
<li><b>Regions</b> colours the plane by the category a new point would join there. With dual vigilance the
fainter shade is where a point would only start a new category in that cluster; with ARTMAP the colours are
the predicted classes and the fainter shade is where a point would fail the baseline match test.</li>
<li><b>Right-drag</b> from a category: an arrow follows the cursor and shows that category's choice T and match M
at the cursor, and whether it would learn the point there.</li>
<li><b>History</b> slider and the event log let you travel to any recorded step.</li>
<li><b>Enlarge</b> (F) hides the event log and point details; the selected point's essentials then
appear in a card in the plot's corner.</li>
<li>Select a point and press <b>Replay decision</b> to follow exactly why it got its category, or
<b>Decide now</b> (⚡) to present a waiting point next.</li>
<li>Changing a parameter re-learns the points processed so far, so you can compare settings directly.</li>
</ul>
<p>Shortcuts: Space play/pause · → step · ← step back · Home start · End run to end ·
1 / 2 / 3 inspect / add / remove · R regions · U unbounded · F enlarge plot ·
T light / dark theme (also the ☀ / ☾ button in the top-right corner).</p>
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
