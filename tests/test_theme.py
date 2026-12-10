import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtGui import QColor  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from gui.controllers.application_controller import ApplicationController  # noqa: E402
from gui.theme import apply_theme, requested_theme  # noqa: E402
from gui.visualization.palette import DARK, LIGHT, theme  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    from gui.main_window import MainWindow

    apply_theme(app, "dark")
    window = MainWindow(ApplicationController())
    window.show()
    yield window
    window.close()
    apply_theme(app, "dark")


def test_requested_theme_from_flag_or_environment():
    assert requested_theme(["gui"], {}) == "dark"
    assert requested_theme(["gui", "--light"], {}) == "light"
    assert requested_theme(["gui"], {"ART_THEME": "Light"}) == "light"
    assert requested_theme(["gui", "--dark"], {"ART_THEME": "light"}) == "dark"
    assert requested_theme(["gui"], {"ART_THEME": "neon"}) == "dark"


def test_themes_define_distinct_category_colours():
    for t in (DARK, LIGHT):
        assert len(set(t.categories)) == len(t.categories) == len(DARK.categories)
        assert set(t.states) == {"active", "rejected", "resonant"}
        assert set(t.status) == set(DARK.status)


def test_light_theme_switches_live(app, window):
    controller = window._controller
    controller.set_show_regions(True)
    for _ in range(12):
        controller.step()
    controller.select_category(0)
    dark_style = app.styleSheet()
    plot = window.dataset_panel.plot
    assert plot.backgroundBrush().color() == QColor(DARK.plot_bg)

    window.act_light.trigger()

    assert theme() is LIGHT and window.act_light.isChecked()
    assert app.styleSheet() != dark_style and LIGHT.panel in app.styleSheet()
    assert plot.backgroundBrush().color() == QColor(LIGHT.plot_bg)
    assert window.network_panel.view.backgroundBrush().color() == QColor(LIGHT.plot_bg)
    log_item = window.log_panel._items[0]
    assert log_item.foreground(0).color() == QColor(LIGHT.muted), "event log rebuilt in the new colours"
    app.processEvents()
    window.grab()  # every panel paints without raising

    window.set_theme("dark")
    assert theme() is DARK and not window.act_light.isChecked()
    assert app.styleSheet() == dark_style
    assert plot.backgroundBrush().color() == QColor(DARK.plot_bg)
