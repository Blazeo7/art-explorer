"""Light-theme screenshots for the presentation, rendered headless.

Run from the repository root:  PYTHONPATH=src python docs/presentation/make_screenshots.py
Writes the PNGs into docs/presentation/img/.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QElapsedTimer  # noqa: E402
from PyQt6.QtWidgets import QAbstractItemView, QApplication  # noqa: E402

from gui.controllers.application_controller import ApplicationController  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from gui.models import Dataset  # noqa: E402
from gui.theme import apply_theme  # noqa: E402
from gui.visualization.dataset_plot import DatasetPlot  # noqa: E402

OUT = Path(__file__).resolve().parent / "img"
WINDOW_SIZE = (1600, 1000)
PLOT_SIZE = (900, 900)


def settle(app: QApplication, ms: int = 300) -> None:
    """Process events for a while (lets debounced region updates and layouts finish)."""
    timer = QElapsedTimer()
    timer.start()
    while timer.elapsed() < ms:
        app.processEvents()


def window_shot(app: QApplication) -> None:
    """Full window, Fuzzy ART mid-run, right after a category was rejected during the search."""
    controller = ApplicationController()
    window = MainWindow(controller)
    window.resize(*WINDOW_SIZE)
    window.show()
    window.dataset_panel.regions_btn.setChecked(True)
    controller.run_to_end()
    describe = controller.view().algorithm.describe_event
    # The first moment the search has rejected two categories and still has a candidate left.
    for target in [e for e in controller.view().events if e.type_name == "CATEGORY_REJECTED"]:
        controller.seek(target.step)
        rejected = list(controller.view().category_states.values()).count("rejected")
        if rejected >= 2 and "no candidates" not in describe(target):
            break
    settle(app)
    log = window.log_panel
    log.tree.scrollToItem(log._items[target.step - 1], QAbstractItemView.ScrollHint.PositionAtCenter)
    settle(app, 100)
    window.grab().save(str(OUT / "window-light.png"))
    print(f"window-light.png: step {target.step}, {describe(target)}")
    window.close()


def plot_shot(app: QApplication, name: str, algorithm: str, values: dict) -> None:
    """Only the dataset plot after the whole run, regions on, without the last point's search highlights."""
    controller = ApplicationController()
    plot = DatasetPlot()
    plot.resize(*PLOT_SIZE)
    plot.view_rect_changed.connect(controller.set_region_view)
    controller.set_algorithm(algorithm)
    controller.set_parameters(values)
    controller.set_dataset(Dataset.generate_blobs(seed=1))
    controller.set_show_regions(True)
    controller.run_to_end()
    plot.show()
    plot.update_view(controller.view())
    settle(app)  # the plot reports its visible area; the controller recomputes the region map for it
    view = replace(controller.view(), current_input=None, category_states={}, category_notes={})
    plot.update_view(view)
    settle(app, 100)
    plot.grab().save(str(OUT / name))
    clusters = {c.cluster for c in view.categories if c.cluster is not None}
    print(f"{name}: {len(view.categories)} categories" + (f" in {len(clusters)} clusters" if clusters else ""))
    plot.deleteLater()
    settle(app, 50)


def main() -> int:
    app = QApplication(sys.argv)
    apply_theme(app, "light")
    OUT.mkdir(parents=True, exist_ok=True)
    window_shot(app)
    plot_shot(app, "rho-low.png", "fuzzy_art", {"rho": 0.6})
    plot_shot(app, "rho-high.png", "fuzzy_art", {"rho": 0.9})
    plot_shot(app, "dual-vigilance-light.png", "dual_vigilance_fuzzy_art", {"rho": 0.9, "rho_lb": 0.85})
    return 0


if __name__ == "__main__":
    sys.exit(main())
