"""Builds the GUI's adapters from catalog.yaml.

Each family in the catalog names its adapter class (the family's geometry and
formulas, see `FAMILY_ADAPTERS`) and, per mode, the `art.algorithms` class to
run. The adapter for one (family, mode) pair is the mode's mixin
(`MODE_MIXINS`) on top of the family's adapter, with the catalog's texts and
parameter editors as class attributes. Nothing else needs a module of its own.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import yaml

import art.algorithms
from gui.algorithms.base import AlgorithmAdapter, ParameterSpec
from gui.algorithms.fuzzy import FuzzyARTAdapter
from gui.algorithms.gaussian import GaussianARTAdapter
from gui.algorithms.hypersphere import HypersphereARTAdapter
from gui.algorithms.modes import ARTMAPAdapterMixin, DualVigilanceAdapterMixin

CATALOG_PATH = Path(__file__).with_name("catalog.yaml")

FAMILY_ADAPTERS = {cls.__name__: cls for cls in (FuzzyARTAdapter, HypersphereARTAdapter, GaussianARTAdapter)}
MODE_MIXINS = {"art": None, "dual_vigilance": DualVigilanceAdapterMixin, "artmap": ARTMAPAdapterMixin}

_SPEC_FIELDS = {f.name for f in fields(ParameterSpec)} - {"key"}


@dataclass(frozen=True)
class ModeSpec:
    """One entry of the mode selector (ART | Dual | ARTMAP)."""

    key: str
    label: str
    icon: str = ""
    tooltip: str = ""


def plural(noun: str) -> str:
    return noun + ("es" if noun.endswith(("x", "s")) else "s")


def with_article(noun: str) -> str:
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def load_catalog(path: Path = CATALOG_PATH) -> Tuple[AlgorithmAdapter, ...]:
    """Every family in every mode it lists, families in file order, each family's modes in mode order."""
    with open(path, encoding="utf-8") as fh:
        catalog = yaml.safe_load(fh)
    modes = {key: ModeSpec(key, m["label"], m.get("icon", ""), m.get("tooltip", ""))
             for key, m in catalog["modes"].items()}
    adapters: List[AlgorithmAdapter] = []
    for family_key, family in catalog["families"].items():
        for mode_key in catalog["modes"]:
            if mode_key in family["classes"]:
                adapters.append(_build(family_key, family, mode_key, catalog["modes"][mode_key], modes[mode_key]))
    return tuple(adapters)


def _build(family_key: str, family: Mapping[str, Any], mode_key: str, mode: Mapping[str, Any],
           mode_spec: ModeSpec) -> AlgorithmAdapter:
    noun = family["noun"]
    variant = (family.get("modes") or {}).get(mode_key) or {}
    context = {
        "key": family_key, "name": family["name"], "base": family["name"], "noun": noun,
        "nouns": plural(noun), "Nouns": plural(noun).capitalize(), "a_noun": with_article(noun),
        "citation": variant.get("citation", ""), "note": variant.get("note", ""),
    }

    def text(field: str, fallback: str) -> str:
        template = mode.get(field)
        return fallback if template is None else template.format_map(context)

    algorithm_class = getattr(art.algorithms, family["classes"][mode_key])
    attrs = {
        "key": text("key", family_key),
        "name": text("name", family["name"]),
        "family": family["name"],
        "family_key": family_key,
        "mode": mode_key,
        "mode_spec": mode_spec,
        "icon": family.get("icon", ""),
        "region_noun": noun,
        "summary": " ".join(text("summary", family["summary"]).split()),
        "explanation_html": text("explanation", family["explanation"]),
        "algorithm_class": algorithm_class,
        "parameters": _parameters(family["parameters"], mode.get("parameters"), variant.get("defaults", {}),
                                  context),
    }
    base = FAMILY_ADAPTERS[family["adapter"]]
    mixin = MODE_MIXINS[mode_key]
    bases = (mixin, base) if mixin is not None else (base,)
    cls = type(algorithm_class.__name__ + "Adapter", bases, attrs)
    adapter = cls()
    unknown = set(adapter.default_values()) - {f.name for f in fields(algorithm_class.parameters_class)}
    if unknown:
        raise ValueError(f"{adapter.name}: editors for unknown parameters {sorted(unknown)}")
    return adapter


def _parameters(base: Mapping[str, Mapping[str, Any]], overrides: Optional[Mapping[str, Mapping[str, Any]]],
                defaults: Mapping[str, Any], context: Mapping[str, str]) -> Tuple[ParameterSpec, ...]:
    """The family's editors, changed and extended by the mode's, with the variant's defaults."""
    specs: Dict[str, ParameterSpec] = {key: _spec(key, values) for key, values in base.items()}
    order = list(specs)
    anchor: Optional[str] = None
    for key, values in (overrides or {}).items():
        values = {k: v.format_map(context) if isinstance(v, str) else v for k, v in values.items()}
        like = values.pop("like", None)
        if key in specs:
            specs[key] = _spec(key, values, specs[key])
        else:
            specs[key] = _spec(key, values, specs[like] if like else None)
            order.insert(order.index(anchor) + 1 if anchor in order else len(order), key)
        anchor = key
    for key, value in defaults.items():
        if key not in specs:
            raise ValueError(f"default for unknown parameter {key!r}")
        specs[key] = replace(specs[key], default=value)
    return tuple(specs[key] for key in order)


def _spec(key: str, values: Mapping[str, Any], like: Optional[ParameterSpec] = None) -> ParameterSpec:
    unknown = set(values) - _SPEC_FIELDS
    if unknown:
        raise ValueError(f"parameter {key!r}: unknown fields {sorted(unknown)}")
    values = {k: " ".join(v.split()) if k == "hint" else v for k, v in values.items()}
    return replace(like, key=key, **values) if like is not None else ParameterSpec(key=key, **values)
