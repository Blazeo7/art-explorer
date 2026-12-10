"""README screenshots, rendered headless.

Run from the repository root:  PYTHONPATH=src env/bin/python scripts/make_screenshots.py
Writes the PNGs into docs/screenshots/.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QElapsedTimer, QPointF, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QAbstractItemView, QApplication  # noqa: E402

from gui.controllers.application_controller import ApplicationController  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from gui.models import Dataset  # noqa: E402
from gui.theme import apply_theme  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
WINDOW_SIZE = (1600, 1000)


def settle(app: QApplication, ms: int = 350) -> None:
    """Process events for a while (debounced region updates, layouts, animations)."""
    timer = QElapsedTimer()
    timer.start()
    while timer.elapsed() < ms:
        app.processEvents()


def moons(seed: int = 3, spread: float = 0.015) -> Dataset:
    """Two interleaved half-moons (one class each): a shape a single box, circle or ellipse cannot cover."""
    return Dataset.generate("moons", per_cluster=40, spread=spread, seed=seed)


def window(app: QApplication, theme_name: str, algorithm: str, mode: str, dataset: Dataset):
    apply_theme(app, theme_name)
    controller = ApplicationController()
    win = MainWindow(controller)
    win.resize(*WINDOW_SIZE)
    win.show()
    controller.set_algorithm(algorithm)
    controller.set_mode(mode)
    controller.set_dataset(dataset)
    return controller, win


def scroll_log_to(win: MainWindow, step: int) -> None:
    log = win.log_panel
    log.tree.scrollToItem(log._items[step - 1], QAbstractItemView.ScrollHint.PositionAtCenter)


def main_window_shot(app: QApplication) -> None:
    """Dual vigilance Hypersphere ART right after a point joined a cluster, probing a category."""
    controller, win = window(app, "dark", "hypersphere_art", "dual_vigilance", moons())
    controller.run_to_end()
    joins = [e for e in controller.view().events if e.type_name == "CATEGORY_CREATED" and "parent" in e.data]
    target = joins[len(joins) // 2]
    controller.seek(target.step)
    settle(app)
    scroll_log_to(win, target.step)
    plot = win.dataset_panel.plot
    view = controller.view()
    probed = next(c for c in view.categories if c.n_points > 2)
    mid = probed.shape.midpoint

    def px(x, y):
        return plot.mapFromScene(plot._vb.mapViewToScene(QPointF(x, y)))

    QTest.mousePress(plot.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, px(*mid))
    QTest.mouseMove(plot.viewport(), px(mid[0] + 0.12, mid[1] - 0.1))
    settle(app, 150)
    win.grab().save(str(OUT / "main-window.png"))
    QTest.mouseRelease(plot.viewport(), Qt.MouseButton.RightButton)
    win.close()


def fuzzy_step_shot(app: QApplication) -> None:
    """Fuzzy ART mid-search, right after a category was rejected."""
    controller, win = window(app, "dark", "fuzzy_art", "art", Dataset.generate_blobs(seed=1))
    controller.run_to_end()
    describe = controller.view().algorithm.describe_event
    for target in [e for e in controller.view().events if e.type_name == "CATEGORY_REJECTED"]:
        controller.seek(target.step)
        rejected = list(controller.view().category_states.values()).count("rejected")
        if rejected >= 2 and "no candidates" not in describe(target):
            break
    settle(app)
    scroll_log_to(win, target.step)
    settle(app, 100)
    win.grab().save(str(OUT / "fuzzy-art-step.png"))
    win.close()


def regions_shot(app: QApplication) -> None:
    """Light theme, dual vigilance Gaussian ART with regions: learns (strong) vs joins the cluster (faded)."""
    controller, win = window(app, "light", "gaussian_art", "dual_vigilance", moons(seed=5))
    controller.set_parameters({"rho": 0.3, "rho_lb": 0.01})
    win.dataset_panel.regions_btn.setChecked(True)
    controller.run_to_end()
    settle(app, 500)
    win.grab().save(str(OUT / "regions-light.png"))
    win.close()


def artmap_shot(app: QApplication) -> None:
    """Fuzzy ARTMAP right after match tracking: the wrong-class box is rejected and ρ is raised."""
    controller, win = window(app, "dark", "fuzzy_art", "artmap", moons(seed=3, spread=0.03))
    controller.run_to_end()
    tracking = [e for e in controller.view().events if e.type_name == "MATCH_TRACKING"]
    target = tracking[len(tracking) // 2]
    controller.seek(target.step)
    settle(app)
    scroll_log_to(win, target.step)
    settle(app, 100)
    win.grab().save(str(OUT / "artmap-match-tracking.png"))
    win.close()


def card_shots(app: QApplication) -> None:
    """The inspector card for a waiting point and for a category, cropped from the plot."""
    controller, win = window(app, "dark", "fuzzy_art", "art", Dataset.generate_blobs(seed=1))
    for _ in range(60):
        controller.step()
    panel = win.dataset_panel
    waiting = controller.view().processed + 5
    controller.select_sample(waiting)
    settle(app)
    panel.plot.grab(panel.card.geometry().adjusted(-1, -1, 1, 1)).save(str(OUT / "inspect-point.png"))
    controller.select_category(1)
    settle(app)
    panel.plot.grab(panel.card.geometry().adjusted(-1, -1, 1, 1)).save(str(OUT / "inspect-category.png"))
    win.close()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    main_window_shot(app)
    fuzzy_step_shot(app)
    regions_shot(app)
    artmap_shot(app)
    card_shots(app)
    apply_theme(app, "dark")
    print(f"Screenshots written to {OUT}")


if __name__ == "__main__":
    main()
