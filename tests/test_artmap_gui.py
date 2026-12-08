"""ARTMAP in the GUI: classes through the controller, colours, the map field, the add tool's classes."""

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication  # noqa: E402

from gui.controllers.application_controller import ApplicationController  # noqa: E402
from gui.models import Dataset  # noqa: E402

# two classes; the third point (class 1) lands inside the box of the first two (class 0) with ρ̄ = 0
POINTS = np.array([[0.2, 0.2], [0.4, 0.4], [0.3, 0.3], [0.8, 0.8], [0.25, 0.3]])
LABELS = [0, 0, 1, 1, -1]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def controller(app):
    c = ApplicationController()
    c.set_algorithm("fuzzy_artmap")
    c.set_dataset(Dataset(POINTS, "classes", labels=LABELS))
    notices, errors = [], []
    c.notice.connect(notices.append)
    c.error_occurred.connect(errors.append)
    c.notices, c.errors = notices, errors
    return c


def test_categories_take_the_class_and_colour_of_their_points(controller):
    controller.run_to_end()
    view = controller.view()
    assert view.supervised and not controller.errors
    names = [e.type_name for e in view.events]
    assert "LABEL_CHECKED" in names and "MATCH_TRACKING" in names and names[-1] == "CLASS_PREDICTED"
    assert view.class_of == {c.id: c.label for c in view.categories}
    for index, label in enumerate(LABELS[:4]):
        assert view.predicted_label(index) == label, "a training point ends in a category of its class"
        assert view.color_index(view.assignments[index]) == label
    test_category = view.assignments[4]
    assert view.predicted_label(4) == view.class_of[test_category] and view.sample_label(4) is None
    assert "(class " in view.category_name(test_category)


def test_match_tracking_phase_and_wording(controller):
    controller.run_to_end()
    view = controller.view()
    adapter = view.algorithm
    tracking = next(e for e in view.events if e.type_name == "MATCH_TRACKING")
    assert adapter.event_phase(tracking) == "REJECTION" and adapter.event_tone(tracking) == "rejected"
    assert "Match tracking" in adapter.describe_event(tracking) and "ρ = match + ε" in adapter.event_details(tracking)
    check = next(e for e in view.events if e.type_name == "LABEL_CHECKED")
    assert adapter.event_phase(check) == "LABEL_CHECK"
    assert [p.key for p in adapter.phases] == [
        "CHOICE", "SELECTION", "VIGILANCE", "LABEL_CHECK", "REJECTION", "RESONANCE", "LEARNING"]
    predicted = view.events[-1]
    assert adapter.assignment(predicted) == predicted.category_id
    assert "prediction is class" in adapter.describe_event(predicted)
    story = adapter.decision_story([e for e in view.events if e.input_index == tracking.input_index])
    assert any("Match tracking" in line.text for line in story)


def test_regions_show_the_predicted_class_everywhere(controller):
    controller.run_to_end()
    controller.set_show_regions(True)
    view = controller.view()
    assert (view.regions >= 0).all(), "ARTMAP classifies every location"
    classes = {view.class_of[int(c)] for c in np.unique(view.regions)}
    assert classes == {0, 1}


def test_add_points_with_the_chosen_class(controller):
    controller.set_add_label(1)
    controller.add_point((0.9, 0.1))
    assert controller.view().dataset.labels[-1] == 1 and controller.view().add_label == 1
    controller.set_add_label(None)
    controller.add_point((0.1, 0.9))
    assert controller.view().dataset.labels[-1] == -1
    controller.add_point((0.5, 0.5), 3)
    assert controller.view().dataset.labels[-1] == 3
    controller.run_to_end()
    assert 3 in controller.view().class_of.values()


def test_notice_when_artmap_meets_unlabeled_points(app):
    c = ApplicationController()
    notices = []
    c.notice.connect(notices.append)
    c.set_dataset(Dataset(POINTS, "plain"))
    c.set_algorithm("gaussian_artmap")
    assert "learns from classes" in notices[-1]
    c.run_to_end()
    assert c.view().categories == () and all(e.type_name != "CATEGORY_CREATED" for e in c.view().events)


def test_unsupervised_modes_ignore_classes(controller):
    controller.set_mode("art")
    controller.run_to_end()
    view = controller.view()
    assert not view.supervised and view.class_of == {}
    assert all(c.label is None for c in view.categories)


def test_probe_reports_the_category_class(controller):
    controller.run_to_end()
    probe = controller.probe(0, (0.25, 0.25))
    assert probe.label == controller.view().class_of[0] and probe.vigilance == 0.0


def test_inspector_shows_true_and_predicted_class(controller):
    from gui.inspection import summarize_category, summarize_point

    controller.run_to_end()
    controller.select_sample(4)
    summary = summarize_point(controller.view())
    captions = [caption for caption, _ in summary.class_rows]
    assert captions == ["Class", "Predicted"] and "test point" in summary.class_rows[0][1]
    assert "Test point" in summary.status_text
    controller.select_sample(0)
    assert [c for c, _ in summarize_point(controller.view()).class_rows] == ["Class"]
    controller.select_category(0)
    assert "Class" in [c for c, _ in summarize_category(controller.view()).rows]


def test_network_draws_the_map_field(controller):
    from PyQt6.QtWidgets import QGraphicsSimpleTextItem

    from gui.main_window import MainWindow

    window = MainWindow(controller)  # loads its own start dataset
    controller.set_dataset(Dataset(POINTS, "classes", labels=LABELS))
    controller.run_to_end()
    tracking = next(e for e in controller.view().events if e.type_name == "MATCH_TRACKING")
    controller.seek(tracking.step)
    scene = window.network_panel.view.scene()
    texts = [i.text() for i in scene.items() if isinstance(i, QGraphicsSimpleTextItem)]
    assert "Map field (classes)" in texts and "class 0" in texts and "class 1" in texts
    assert any(t.startswith("match tracking: ρ = ") for t in texts)
    controller.set_mode("art")
    texts = [i.text() for i in scene.items() if isinstance(i, QGraphicsSimpleTextItem)]
    assert "Map field (classes)" not in texts
    window.close()


def test_class_chips_appear_with_the_add_tool(controller):
    from gui.main_window import MainWindow
    from gui.visualization.dataset_plot import ADD, INSPECT

    window = MainWindow(controller)
    controller.set_dataset(Dataset(POINTS, "classes", labels=LABELS))
    window.show()
    panel = window.dataset_panel
    assert not panel.class_picker.isVisible()
    panel.set_mode(ADD)
    picker = panel.class_picker
    assert picker.isVisible()
    assert list(picker.buttons) == [0, 1, "new", "none"]
    assert picker.buttons["none"].isChecked(), "no class chosen yet"
    picker.buttons[1].click()
    assert controller.view().add_label == 1 and picker.buttons[1].isChecked()
    picker.buttons["new"].click()
    assert controller.view().add_label == 2 and list(picker.buttons) == [0, 1, 2, "new", "none"]
    controller.set_mode("art")
    assert not picker.isVisible()
    panel.set_mode(INSPECT)
    window.close()


def test_dataset_dialog_generates_shapes(app):
    from gui.dialogs.dataset_dialog import DatasetGeneratorDialog

    dialog = DatasetGeneratorDialog()
    dialog.random_seed.setChecked(False)
    dialog.shape.setCurrentIndex(dialog.shape.findData("moons"))
    assert not dialog.clusters.isEnabled() and not dialog.dims.isEnabled()
    ds = dialog.dataset()
    assert ds.classes == (0, 1) and ds.n_dims == 2
    dialog.shape.setCurrentIndex(dialog.shape.findData("checkerboard"))
    assert dialog.clusters.isEnabled() and dialog.clusters.minimum() == 2
    dialog.shape.setCurrentIndex(dialog.shape.findData("blobs"))
    assert dialog.dims.isEnabled()
    dialog.close()
