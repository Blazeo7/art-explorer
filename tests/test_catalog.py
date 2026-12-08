"""The adapters built from catalog.yaml."""

import dataclasses

import pytest

pytest.importorskip("PyQt6")
pytest.importorskip("yaml")

from art.algorithms import (  # noqa: E402
    DualVigilanceGaussianART,
    FuzzyART,
    FuzzyARTMAP,
    HypersphereARTMAP,
)
from gui.algorithms import (  # noqa: E402
    ALGORITHMS,
    ARTMAPAdapterMixin,
    DualVigilanceAdapterMixin,
    FuzzyARTAdapter,
    GaussianARTAdapter,
    load_catalog,
)
from gui.algorithms.catalog import CATALOG_PATH  # noqa: E402

BY_KEY = {a.key: a for a in ALGORITHMS}


def test_every_family_in_every_mode():
    assert list(BY_KEY) == [
        "fuzzy_art", "dual_vigilance_fuzzy_art", "fuzzy_artmap",
        "hypersphere_art", "dual_vigilance_hypersphere_art", "hypersphere_artmap",
        "gaussian_art", "dual_vigilance_gaussian_art", "gaussian_artmap",
    ]
    assert [a.mode for a in ALGORITHMS[:3]] == ["art", "dual_vigilance", "artmap"]


def test_adapters_compose_the_mode_mixin_with_the_family():
    assert type(BY_KEY["fuzzy_art"]) is not FuzzyARTAdapter and isinstance(BY_KEY["fuzzy_art"], FuzzyARTAdapter)
    dv = BY_KEY["dual_vigilance_gaussian_art"]
    assert isinstance(dv, DualVigilanceAdapterMixin) and isinstance(dv, GaussianARTAdapter)
    assert dv.algorithm_class is DualVigilanceGaussianART
    artmap = BY_KEY["fuzzy_artmap"]
    assert isinstance(artmap, ARTMAPAdapterMixin) and artmap.supervised and artmap.algorithm_class is FuzzyARTMAP
    assert not BY_KEY["fuzzy_art"].supervised and BY_KEY["fuzzy_art"].algorithm_class is FuzzyART


def test_names_and_texts_are_filled_in():
    assert BY_KEY["hypersphere_artmap"].name == "Hypersphere ARTMAP"
    assert BY_KEY["dual_vigilance_fuzzy_art"].name == "Dual Vigilance Fuzzy ART"
    for adapter in ALGORITHMS:
        texts = [adapter.name, adapter.summary, adapter.explanation_html, *(p.hint for p in adapter.parameters)]
        assert all("{" not in t and "}" not in t for t in texts), adapter.key
        assert adapter.summary and adapter.explanation_html.lstrip().startswith("<h3>")
        assert adapter.family in ("Fuzzy ART", "Hypersphere ART", "Gaussian ART")
        assert adapter.mode_spec is not None and adapter.mode_spec.key == adapter.mode


@pytest.mark.parametrize("adapter", ALGORITHMS, ids=lambda a: a.key)
def test_default_values_build_valid_parameters(adapter):
    params = adapter.build_parameters(adapter.default_values())
    assert isinstance(params, adapter.algorithm_class.parameters_class)
    adapter.build_parameters(adapter.default_values(), unbounded=True)
    editable = {f.name for f in dataclasses.fields(params)}
    assert set(adapter.default_values()) <= editable


def test_mode_specs_change_and_extend_the_family_editors():
    keys = [p.key for p in BY_KEY["dual_vigilance_fuzzy_art"].parameters]
    assert keys[:3] == ["rho", "rho_lb", "beta"], "rho_lb follows rho"
    specs = {p.key: p for p in BY_KEY["dual_vigilance_fuzzy_art"].parameters}
    assert specs["rho"].label == "Upper vigilance" and specs["rho"].default == 0.9
    assert specs["rho_lb"].maximum == specs["rho"].maximum and specs["rho_lb"].default == 0.8
    artmap = {p.key: p for p in BY_KEY["gaussian_artmap"].parameters}
    assert artmap["rho"].label == "Baseline vigilance" and artmap["rho"].decimals == 3, "keeps the family's format"
    assert artmap["epsilon"].default == 0.001
    assert [p.key for p in BY_KEY["gaussian_artmap"].parameters] == ["rho", "epsilon", "gamma"]


def test_auto_value_becomes_none():
    adapter = BY_KEY["hypersphere_artmap"]
    assert adapter.build_parameters({"r_bar": 0.0}).r_bar is None
    assert adapter.build_parameters({"r_bar": 2.0}).r_bar == 2.0
    assert isinstance(adapter.create(), HypersphereARTMAP)


def test_unbounded_only_editors_are_left_out_in_the_unit_box():
    adapter = BY_KEY["fuzzy_artmap"]
    assert adapter.build_parameters(adapter.default_values()).sigmoid_scale is None
    assert adapter.build_parameters(adapter.default_values(), unbounded=True).sigmoid_scale == 0.25


def test_dual_vigilance_reach_comes_from_the_family_match_region():
    import numpy as np

    adapter = BY_KEY["dual_vigilance_hypersphere_art"]
    params = adapter.build_parameters({"rho": 0.9, "rho_lb": 0.6, "r_bar": 1.0})
    reach = adapter.reach_shape(np.array([0.5, 0.5, 0.05]), 2, params)
    assert reach.kind == "sphere" and reach.radius == pytest.approx(0.4)
    assert BY_KEY["dual_vigilance_fuzzy_art"].reach_shape(np.zeros(4), 2, None) is None


def _write(tmp_path, text):
    path = tmp_path / "catalog.yaml"
    path.write_text(CATALOG_PATH.read_text(encoding="utf-8").replace(*text), encoding="utf-8")
    return path


def test_unknown_spec_field_is_reported(tmp_path):
    path = _write(tmp_path, ("        label: Learning rate\n", "        label: Learning rate\n        colour: red\n"))
    with pytest.raises(ValueError, match="colour"):
        load_catalog(path)


def test_editor_for_a_parameter_the_algorithm_lacks_is_reported(tmp_path):
    path = _write(tmp_path, ("      gamma:\n", "      delta:\n"))
    with pytest.raises((ValueError, TypeError)):
        load_catalog(path)
