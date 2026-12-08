import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication  # noqa: E402

from gui.algorithms import ALGORITHMS  # noqa: E402
from gui.controllers.application_controller import ApplicationController  # noqa: E402
from gui.models import Dataset  # noqa: E402

POINTS = [[0.2, 0.8], [0.21, 0.79], [0.9, 0.1], [0.88, 0.12]]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def controller(app):
    c = ApplicationController()
    c.set_dataset(Dataset(np.array(POINTS), "test"))
    errors = []
    c.error_occurred.connect(errors.append)
    c.errors = errors
    return c


def test_initial_view(controller):
    view = controller.view()
    assert view.status == "ready"
    assert view.n_inputs == 4
    assert view.position == 0
    assert view.algorithm.key == "fuzzy_art"


def test_run_to_end_assigns_every_point(controller):
    controller.run_to_end()
    view = controller.view()
    assert view.status == "completed"
    assert view.processed == 4
    assert view.assignments == {0: 0, 1: 0, 2: 1, 3: 1}
    assert {c.id: c.n_points for c in view.categories} == {0: 2, 1: 2}
    assert all(c.shape is not None and c.shape.kind == "box" for c in view.categories)


def test_seek_keeps_recorded_future(controller):
    controller.run_to_end()
    latest = controller.view().latest_step
    controller.seek(3)
    view = controller.view()
    assert view.position == 3
    assert view.latest_step == latest
    assert len(view.events) == latest
    assert view.processed == 1


def test_add_point_after_completion(controller):
    controller.run_to_end()
    controller.add_point((0.5, 0.5))
    view = controller.view()
    assert view.n_inputs == 5
    assert view.status == "paused"
    assert view.selected_sample == 4
    controller.run_to_end()
    assert 4 in controller.view().assignments


def test_add_point_is_clipped_to_unit_square(controller):
    controller.add_point((1.4, -0.2))
    assert controller.view().dataset.data[-1].tolist() == [1.0, 0.0]


def test_remove_learned_point_relearns(controller):
    controller.run_to_end()
    controller.remove_point(0)
    view = controller.view()
    assert view.n_inputs == 3
    assert view.processed == 3
    assert view.status == "completed"
    assert view.assignments == {0: 0, 1: 1, 2: 1}


def test_remove_point_shifts_selection(controller):
    controller.select_sample(3)
    controller.remove_point(1)
    assert controller.view().selected_sample == 2
    controller.remove_point(2)
    assert controller.view().selected_sample is None


def test_parameter_change_keeps_progress(controller):
    controller.run_to_end()
    assert controller.set_parameters({"rho": 0.0})
    view = controller.view()
    assert view.processed == 4
    assert len(view.categories) == 1, "vigilance 0 accepts everything into one category"
    assert view.parameter_values["rho"] == 0.0


def test_invalid_parameters_rejected(controller):
    assert not controller.set_parameters({"beta": 0.0})
    assert controller.errors
    assert controller.view().parameter_values["beta"] == 1.0


def test_show_decision_runs_until_decided(controller):
    controller.show_decision(2)
    view = controller.view()
    record = view.selected_record
    assert view.selected_sample == 2
    assert record.end_step == view.position
    assert view.assignments[2] == record.category
    assert view.processed == 3


def test_replay_sample_goes_before_presentation(controller):
    controller.run_to_end()
    controller.select_sample(2)
    start = controller.view().selected_record.start_step
    controller.replay_sample(2)
    view = controller.view()
    assert view.position == start - 1
    assert view.selected_events == ()
    assert 2 not in view.assignments
    assert view.processed == 2


def test_selected_events_explain_decision(controller):
    controller.run_to_end()
    controller.select_sample(1)
    view = controller.view()
    story = view.algorithm.decision_story(view.selected_events)
    assert any("accepted" in line.text for line in story)
    assert view.algorithm.match_value(view.selected_events) is not None


def test_regions_map(controller):
    controller.run_to_end()
    controller.set_show_regions(True)
    regions = controller.view().regions
    assert regions is not None and regions.ndim == 2
    assert set(np.unique(regions)) <= {-1, 0, 1}


def test_empty_canvas(controller):
    controller.clear_dataset()
    view = controller.view()
    assert view.status == "empty"
    assert not view.can_play
    controller.add_point((0.4, 0.4))
    assert controller.view().status == "ready"


def test_switch_to_hypersphere_keeps_progress(controller):
    controller.run_to_end()
    controller.set_algorithm("hypersphere_art")
    view = controller.view()
    assert view.algorithm.key == "hypersphere_art"
    assert view.processed == 4
    assert "r_bar" in view.parameter_values
    assert view.assignments == {0: 0, 1: 0, 2: 1, 3: 1}
    shapes = [c.shape for c in view.categories]
    assert all(s is not None and s.kind == "sphere" for s in shapes)
    assert shapes[0].contains(POINTS[0], [0, 1])


def test_hypersphere_auto_and_explicit_radial_extent(controller):
    controller.set_algorithm("hypersphere_art")
    assert controller.set_parameters({"r_bar": 2.0})
    assert controller._parameters.r_bar == 2.0
    assert controller.set_parameters({"r_bar": 0.0})
    assert controller._parameters.r_bar is None


def test_hypersphere_regions_and_story(controller):
    controller.set_algorithm("hypersphere_art")
    controller.run_to_end()
    controller.set_show_regions(True)
    controller.select_sample(1)
    view = controller.view()
    assert view.regions is not None
    story = view.algorithm.decision_story(view.selected_events)
    assert any("accepted" in line.text for line in story)
    assert "circle" in view.algorithm.describe_event(view.selected_events[-1])


def test_unknown_algorithm_reports_error(controller):
    controller.set_algorithm("nope")
    assert controller.errors
    assert controller.view().algorithm.key == "fuzzy_art"


def test_switch_to_gaussian(controller):
    controller.run_to_end()
    controller.set_algorithm("gaussian_art")
    view = controller.view()
    assert view.algorithm.key == "gaussian_art"
    assert view.processed == 4
    assert set(view.parameter_values) == {"rho", "gamma"}
    shapes = [c.shape for c in view.categories]
    assert shapes and all(s is not None and s.kind == "ellipse" for s in shapes)
    # here every learned point still lies inside its category's ellipse (match test region)
    for index, cid in view.assignments.items():
        shape = next(c.shape for c in view.categories if c.id == cid)
        assert shape.contains(POINTS[index], [0, 1])


def test_gaussian_regions_and_story(controller):
    controller.set_algorithm("gaussian_art")
    controller.run_to_end()
    controller.set_show_regions(True)
    controller.select_sample(1)
    view = controller.view()
    assert view.regions is not None
    assert "spread adapts" in view.algorithm.describe_event(view.selected_events[-1])
    assert controller.set_parameters({"rho": 0.5, "gamma": 0.02})
    assert controller.view().processed == 4


DUAL_VIGILANCE = {
    "dual_vigilance_fuzzy_art": ({"rho": 0.95, "rho_lb": 0.8}, "box"),
    "dual_vigilance_hypersphere_art": ({"rho": 0.9, "rho_lb": 0.7}, "circle"),
    "dual_vigilance_gaussian_art": ({"rho": 0.5, "rho_lb": 0.05}, "ellipse"),
}


@pytest.mark.parametrize("key", list(DUAL_VIGILANCE))
def test_dual_vigilance_clusters(controller, key):
    values, noun = DUAL_VIGILANCE[key]
    controller.set_dataset(Dataset(np.array([[0.2, 0.2], [0.35, 0.2], [0.9, 0.9]]), "dv"))
    controller.set_algorithm(key)
    assert controller.set_parameters(values)
    controller.run_to_end()
    view = controller.view()
    # point 2 is too far for C0 but close to its cluster → new box C1 in cluster 0; point 3 starts cluster 1
    assert view.assignments == {0: 0, 1: 1, 2: 2}
    assert view.cluster_of == {0: 0, 1: 0, 2: 1}
    assert view.color_index(1) == view.color_index(0) != view.color_index(2)
    assert view.category_name(1) == "C1 (cluster A)"
    controller.select_sample(1)
    view = controller.view()
    story = view.algorithm.decision_story(view.selected_events)
    assert any(f"New {noun} C1 added to cluster A" in line.text for line in story)
    created = view.selected_events[-1]
    assert view.algorithm.describe_event(created).startswith(f"New {noun} C1 is created")
    vigilance = next(e for e in view.selected_events if e.type_name == "VIGILANCE_TESTED")
    assert "lower vigilance ρ_lb" in view.algorithm.event_details(vigilance)


@pytest.mark.parametrize("key", list(DUAL_VIGILANCE))
def test_dual_vigilance_lower_clamped_to_upper(controller, key):
    controller.set_algorithm(key)
    assert controller.set_parameters({"rho": 0.005})
    values = controller.view().parameter_values
    assert values["rho"] == 0.005 and values["rho_lb"] == 0.005
    assert not controller.errors


def test_plain_algorithms_have_no_clusters(controller):
    controller.run_to_end()
    view = controller.view()
    assert not view.has_clusters
    assert view.color_index(1) == 1
    assert view.category_name(1) == "C1"


def test_point_summary_follows_the_simulation(controller):
    from gui.inspection import summarize_point

    assert summarize_point(controller.view()) is None
    controller.select_sample(2)
    waiting = summarize_point(controller.view())
    assert waiting.status_key == "waiting" and waiting.decision_label == "Run until decided"
    assert not waiting.can_replay
    controller.show_decision(2)
    decided = summarize_point(controller.view())
    assert decided.status_key == "created" and "C1" in decided.category_html
    assert decided.decision_label == "Show decision" and not decided.can_decide
    assert decided.match_text != "–"
    controller.seek(0)
    before = summarize_point(controller.view())
    assert before.status_key == "waiting" and before.can_decide and before.can_replay


def test_enlarged_plot_hides_event_log(app):
    from gui.main_window import MainWindow

    window = MainWindow(ApplicationController())
    window.show()
    window.dataset_panel.toggle_expanded()
    assert not window.details_area.isVisibleTo(window)
    assert window.act_expand.isChecked()
    window.dataset_panel.toggle_expanded()
    assert window.details_area.isVisibleTo(window) and not window.act_expand.isChecked()
    window.close()


def test_inspector_card_shows_point_or_category(app):
    from gui.main_window import MainWindow

    controller = ApplicationController()
    window = MainWindow(controller)
    window.show()
    card = window.dataset_panel.card
    assert card.isHidden(), "nothing inspected yet"
    controller.run_to_end()
    controller.select_sample(0)
    assert not card.isHidden() and card.title.text().startswith("Point #1")
    assert card.replay_btn.isVisible()
    controller.select_category(1)
    assert controller.view().selected_sample is None, "one thing is inspected at a time"
    assert "C1" in card.title.text() and not card.replay_btn.isVisible()
    assert "Show creation" in card.action_btn.toolTip() and card.action_btn.isEnabled()
    assert not card.decide_btn.isVisible()
    card.close_requested.emit()
    view = controller.view()
    assert view.selected_sample is None and view.selected_category is None and card.isHidden()
    window.close()


@pytest.mark.parametrize("key, expected", [
    ("fuzzy_art", {"Points", "Centre", "x1 range", "x2 range"}),
    ("dual_vigilance_fuzzy_art", {"Points", "Cluster", "Centre", "x1 range", "x2 range"}),
    ("hypersphere_art", {"Points", "Centre", "Radius"}),
    ("gaussian_art", {"Points", "Mean μ", "Spread σ", "Learned n"}),
    ("dual_vigilance_hypersphere_art", {"Points", "Cluster", "Centre", "Radius"}),
    ("dual_vigilance_gaussian_art", {"Points", "Cluster", "Mean μ", "Spread σ", "Learned n"}),
])
def test_category_summary_rows(controller, key, expected):
    from gui.inspection import summarize_category

    controller.set_algorithm(key)
    controller.run_to_end()
    assert summarize_category(controller.view()) is None
    controller.select_category(0)
    summary = summarize_category(controller.view())
    assert {caption for caption, _ in summary.rows} == expected
    assert dict(summary.rows)["Points"] == str(controller.view().categories[0].n_points)


def test_show_category_creation(controller):
    controller.run_to_end()
    controller.select_sample(2)
    controller.show_category_creation(1)
    view = controller.view()
    assert view.last_event.type_name == "CATEGORY_CREATED" and view.last_event.category_id == 1
    controller.show_category_creation(99)
    assert controller.view().position == view.position


def test_category_midpoints(controller):
    from gui.models import CategoryShape

    assert CategoryShape.box([0.2, 0.4], [0.6, 0.5]).midpoint.tolist() == pytest.approx([0.4, 0.45])
    assert CategoryShape.sphere([0.3, 0.3], 0.1).midpoint.tolist() == [0.3, 0.3]
    assert CategoryShape.ellipse([0.1, 0.9], [0.2, 0.05]).midpoint.tolist() == [0.1, 0.9]


@pytest.mark.parametrize("key", [adapter.key for adapter in ALGORITHMS])
def test_center_marks_skip_single_point_categories(app, key):
    from gui.main_window import MainWindow

    controller = ApplicationController()
    window = MainWindow(controller)
    controller.set_algorithm(key)
    # two close points (one category) and one far point (its own category; another class for ARTMAP)
    controller.set_dataset(Dataset(np.array([[0.2, 0.2], [0.22, 0.21], [0.9, 0.9]]), "marks", labels=[0, 0, 1]))
    controller.run_to_end()
    view = controller.view()
    expected = [c for c in view.categories if c.n_points > 1]
    marks_x, marks_y = window.dataset_panel.plot._centers.getData()
    assert len(marks_x) == len(expected) >= 1
    mid = expected[0].shape.midpoint
    assert (marks_x[0], marks_y[0]) == pytest.approx((mid[0], mid[1]))
    window.close()


FAR_POINTS = np.array([[-40.0, 12.0], [-38.0, 13.0], [55.0, -20.0], [57.0, -21.0]])


@pytest.mark.parametrize("key", [adapter.key for adapter in ALGORITHMS])
def test_unbounded_mode_runs_every_algorithm(controller, key):
    controller.set_algorithm(key)
    controller.set_unbounded(True)
    overrides = {"fuzzy_art": {"sigmoid_center": 0.0, "sigmoid_scale": 20.0},
                 "hypersphere_art": {"r_bar": 100.0},
                 "gaussian_art": {"gamma": 5.0}}[controller.view().algorithm.family_key]
    assert controller.set_parameters(overrides)
    assert controller.set_dataset(Dataset(FAR_POINTS, "far", labels=[0, 0, 1, 1]))
    controller.run_to_end()
    view = controller.view()
    assert view.unbounded and view.status == "completed"
    assert view.assignments[0] == view.assignments[1] != view.assignments[2] == view.assignments[3]
    assert not controller.errors


def test_bounded_mode_rejects_far_data_and_clips_points(controller):
    assert not controller.set_dataset(Dataset(FAR_POINTS, "far"))
    controller.add_point((3.0, -2.0))
    assert controller.view().dataset.data[-1].tolist() == [1.0, 0.0]


def test_unbounded_points_are_not_clipped(controller):
    controller.set_unbounded(True)
    controller.add_point((3.0, -2.0))
    assert controller.view().dataset.data[-1].tolist() == [3.0, -2.0]


def test_back_to_unit_box_normalizes(controller):
    controller.set_unbounded(True)
    controller.set_dataset(Dataset(FAR_POINTS, "far"))
    controller.set_unbounded(False)
    data = controller.view().dataset.data
    assert data.min() == 0.0 and data.max() == 1.0


def test_fuzzy_boxes_are_drawn_in_raw_coordinates(controller):
    controller.set_unbounded(True)
    controller.set_parameters({"sigmoid_center": 0.0, "sigmoid_scale": 20.0})
    controller.set_dataset(Dataset(FAR_POINTS, "far"))
    controller.run_to_end()
    shape = controller.view().categories[0].shape
    np.testing.assert_allclose(shape.lower, [-40.0, 12.0], rtol=1e-6)
    np.testing.assert_allclose(shape.upper, [-38.0, 13.0], rtol=1e-6)
    assert controller.view().input_labels[0] == "σ(x1)"


def test_sigmoid_parameters_only_apply_when_unbounded(controller):
    assert controller._parameters.sigmoid_scale is None
    controller.set_unbounded(True)
    assert controller._parameters.sigmoid_scale == 0.25


def test_region_map_follows_the_visible_area(controller):
    controller.run_to_end()
    controller.set_show_regions(True)
    controller.set_region_view(0.2, 0.4, 0.6, 0.9)
    view = controller.view()
    assert view.region_rect == (0.2, 0.4, 0.6, 0.9)
    assert view.regions.shape == (160, 160)
    controller.set_region_view(-5.0, 5.0, -5.0, 5.0)
    assert controller.view().region_rect == (0.0, 1.0, 0.0, 1.0), "unit box limits the map in bounded mode"
    controller.set_unbounded(True)
    controller.set_region_view(-5.0, 5.0, -5.0, 5.0)
    assert controller.view().region_rect == (-5.0, 5.0, -5.0, 5.0)
    assert controller.view().regions.shape == (160, 160)


@pytest.mark.parametrize("key, kind", [("dual_vigilance_hypersphere_art", "sphere"),
                                       ("dual_vigilance_gaussian_art", "ellipse")])
def test_lower_vigilance_reach_is_drawn(app, key, kind):
    from gui.main_window import MainWindow

    controller = ApplicationController()
    window = MainWindow(controller)
    controller.set_dataset(Dataset(np.array([[0.2, 0.2], [0.35, 0.2], [0.9, 0.9]]), "dv"))
    controller.set_algorithm(key)
    assert controller.set_parameters(DUAL_VIGILANCE[key][0])
    controller.run_to_end()
    view = controller.view()
    assert all(c.reach is not None and c.reach.kind == kind for c in view.categories)
    for c in view.categories:  # the reach surrounds the region where the category itself learns
        assert np.all(c.reach.lower <= c.shape.lower + 1e-12) and np.all(c.reach.upper >= c.shape.upper - 1e-12)
    # point 1 joined C0's cluster without passing ρ_ub: it lies inside C0's reach
    assert view.categories[0].reach.contains(view.dataset.data[1], [0, 1])
    reaches = [item for item in window.dataset_panel.plot._reaches if item.isVisible()]
    assert len(reaches) == len(view.categories)
    window.close()


@pytest.mark.parametrize("key", ["fuzzy_art", "dual_vigilance_fuzzy_art", "hypersphere_art", "gaussian_art"])
def test_no_reach_without_a_simple_shape(controller, key):
    controller.set_algorithm(key)
    controller.run_to_end()
    assert all(c.reach is None for c in controller.view().categories)


def test_choice_parameter_slider_is_logarithmic(app):
    from gui.panels.parameter_panel import _FloatEditor

    spec = next(p for p in ALGORITHMS[0].parameters if p.key == "alpha")
    assert (spec.minimum, spec.maximum, spec.log) == (0.0001, 1000.0, True)
    committed = []
    editor = _FloatEditor(spec, lambda: committed.append(editor.value()))
    span = editor.slider.maximum() - editor.slider.minimum()
    editor.slider.setValue(editor.slider.minimum() + span * 4 // 7)  # four of seven decades up: α = 1
    assert committed == [1.0] and editor.spin.value() == 1.0
    editor.set_value(0.001)
    assert editor.slider.value() == span // 7
    editor.set_value(1000.0)
    assert editor.slider.value() == editor.slider.maximum()


def test_decide_now_presents_a_waiting_point_next(controller):
    controller.step()  # point 0 is being processed
    moved = controller.view().dataset.data[3].copy()
    controller.decide_now(3)
    view = controller.view()
    assert view.processed == 2, "the point in progress is finished, then the chosen point is decided"
    assert view.dataset.data[1].tolist() == moved.tolist() and view.selected_sample == 1
    assert view.selected_record.end_step == view.position
    assert view.dataset.n_samples == 4 and not controller.errors


def test_decide_now_on_a_decided_point_shows_its_decision(controller):
    controller.run_to_end()
    controller.seek(0)
    controller.decide_now(2)
    view = controller.view()
    assert view.selected_record.end_step == view.position and view.dataset.data[2].tolist() == POINTS[2]


def test_probe_reports_choice_and_match(controller):
    controller.run_to_end()
    centre = controller.view().categories[0].shape.midpoint
    probe = controller.probe(0, centre)
    assert probe.verdict == "learn" and probe.rank == 1 and probe.match == pytest.approx(1.0, abs=0.3)
    far = controller.probe(0, (1.0, 1.0) if centre[0] < 0.5 else (0.0, 0.0))
    assert far.match < probe.match
    assert controller.probe(99, centre) is None and controller.probe(0, (0.5,)) is None


def test_probe_with_dual_vigilance_can_join_the_cluster(controller):
    controller.set_dataset(Dataset(np.array([[0.2, 0.2]]), "one"))
    controller.set_algorithm("dual_vigilance_hypersphere_art")
    controller.set_parameters({"rho": 0.9, "rho_lb": 0.7, "r_bar": 1.0})
    controller.run_to_end()
    verdicts = [controller.probe(0, (0.2 + d, 0.2)).verdict for d in (0.05, 0.2, 0.5)]
    assert verdicts == ["learn", "join", "reject"]


def test_dual_vigilance_mode_keeps_shared_values(controller):
    assert controller.set_parameters({"rho": 0.6, "beta": 0.5})
    controller.set_mode("dual_vigilance")
    view = controller.view()
    assert view.algorithm.key == "dual_vigilance_fuzzy_art"
    values = view.parameter_values
    assert values["rho"] == 0.6 and values["beta"] == 0.5
    assert values["rho_lb"] == pytest.approx(0.6 * 0.8 / 0.9, abs=0.01) and values["rho_lb"] < values["rho"]
    controller.set_mode("art")
    assert controller.view().algorithm.key == "fuzzy_art" and controller.view().parameter_values["rho"] == 0.6


def test_artmap_mode_keeps_shared_values_but_not_the_vigilance(controller):
    assert controller.set_parameters({"rho": 0.6, "beta": 0.5})
    controller.set_mode("artmap")
    values = controller.view().parameter_values
    assert controller.view().algorithm.key == "fuzzy_artmap"
    assert values["beta"] == 0.5 and values["rho"] == 0.0 and values["epsilon"] == 0.001
    controller.set_mode("dual_vigilance")
    values = controller.view().parameter_values
    assert values["beta"] == 0.5 and (values["rho"], values["rho_lb"]) == (0.9, 0.8)


def test_regions_fade_where_a_point_only_joins_the_cluster(controller):
    controller.set_dataset(Dataset(np.array([[0.3, 0.3], [0.7, 0.7]]), "two"))
    controller.set_algorithm("dual_vigilance_hypersphere_art")
    controller.run_to_end()
    controller.set_show_regions(True)
    view = controller.view()
    covered = view.regions >= 0
    assert view.region_learns[covered].any() and not view.region_learns[covered].all()
    controller.set_algorithm("hypersphere_art")
    view = controller.view()
    assert view.region_learns[view.regions >= 0].all(), "plain variants always learn where they accept"


def test_algorithm_tabs_and_mode_selector(app):
    from gui.main_window import MainWindow

    controller = ApplicationController()
    window = MainWindow(controller)
    panel = window.parameter_panel
    assert list(panel.tabs.buttons) == ["Fuzzy ART", "Hypersphere ART", "Gaussian ART"]
    assert list(panel.modes.buttons) == ["art", "dual_vigilance", "artmap"]
    assert panel.tabs.current() == "Fuzzy ART" and panel.modes.current() == "art"
    panel.modes.buttons["dual_vigilance"].click()
    assert controller.view().algorithm.key == "dual_vigilance_fuzzy_art"
    assert "rho_lb" in panel.form.values()
    panel.tabs.buttons["Gaussian ART"].click()
    assert controller.view().algorithm.key == "dual_vigilance_gaussian_art", "the tab keeps the mode"
    assert panel.modes.current() == "dual_vigilance" and panel.tabs.current() == "Gaussian ART"
    panel.modes.buttons["artmap"].click()
    assert controller.view().algorithm.key == "gaussian_artmap" and "epsilon" in panel.form.values()
    panel.modes.buttons["art"].click()
    assert controller.view().algorithm.key == "gaussian_art" and "rho_lb" not in panel.form.values()
    window.close()


def test_speed_chips_set_the_delay(app):
    from gui.main_window import MainWindow
    from gui.widgets.execution_bar import speed_delay

    controller = ApplicationController()
    window = MainWindow(controller)
    bar = window.dataset_panel.execution
    delays = []
    bar.delay_changed.connect(delays.append)
    bar.speed_buttons[16].click()
    assert bar.speed == 16 and delays == [speed_delay(16)] and controller._timer.interval() == speed_delay(16)
    assert speed_delay(1) == 2 * speed_delay(2)
    window.close()


def test_theme_button_switches_theme(app):
    from gui.main_window import MainWindow
    from gui.visualization.palette import theme

    window = MainWindow(ApplicationController())
    start = theme().name
    window.theme_btn.click()
    assert theme().name != start and window.act_light.isChecked() == (theme().name == "light")
    window.theme_btn.click()
    assert theme().name == start
    window.close()


def test_decide_now_button_on_the_card(app):
    from gui.main_window import MainWindow

    controller = ApplicationController()
    window = MainWindow(controller)
    window.show()
    card = window.dataset_panel.card
    controller.select_sample(5)
    assert card.decide_btn.isVisible() and card.decide_btn.isEnabled()
    card.decide_btn.click()
    view = controller.view()
    assert view.processed == 1 and view.selected_sample == 0 and view.selected_record.end_step == view.position
    assert not card.decide_btn.isEnabled(), "a decided point cannot be decided again"
    window.close()


def test_right_drag_probes_a_category(app):
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtTest import QTest
    from gui.main_window import MainWindow

    controller = ApplicationController()
    window = MainWindow(controller)
    window.resize(1400, 900)
    window.show()
    controller.set_dataset(Dataset(np.array(POINTS), "test"))
    controller.run_to_end()
    app.processEvents()
    plot = window.dataset_panel.plot
    mid = controller.view().categories[0].shape.midpoint

    def px(x, y):
        return plot.mapFromScene(plot._vb.mapViewToScene(QPointF(x, y)))

    QTest.mousePress(plot.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, px(*mid))
    assert plot.probing == 0
    QTest.mouseMove(plot.viewport(), px(0.6, 0.4))
    assert plot._probe_label.isVisible() and plot._probe_line.isVisible()
    assert "C0" in plot._probe_label.toPlainText() and "match M" in plot._probe_label.toPlainText()
    QTest.mouseRelease(plot.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, px(0.6, 0.4))
    assert plot.probing is None and not plot._probe_label.isVisible()
    QTest.mousePress(plot.viewport(), Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, px(-0.5, -0.5))
    assert plot.probing is None, "nothing to probe outside every category with none selected"
    window.close()
