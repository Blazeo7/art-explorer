"""The ART algorithms the GUI offers, built from catalog.yaml.

To offer another family, implement it in `art.algorithms` (usually on
`SearchART`), write its adapter (geometry and formulas, on
`SearchARTAdapter`), register the adapter in `catalog.FAMILY_ADAPTERS` and
describe the family in catalog.yaml. Its modes (dual vigilance, ARTMAP) come
from the mode mixins in `modes.py`.
"""

from gui.algorithms.base import AlgorithmAdapter, ParameterSpec, PhaseSpec, StoryLine
from gui.algorithms.catalog import ModeSpec, load_catalog
from gui.algorithms.fuzzy import FuzzyARTAdapter
from gui.algorithms.gaussian import GaussianARTAdapter
from gui.algorithms.hypersphere import HypersphereARTAdapter
from gui.algorithms.modes import ARTMAPAdapterMixin, DualVigilanceAdapterMixin
from gui.algorithms.search import SearchARTAdapter

ALGORITHMS: tuple[AlgorithmAdapter, ...] = load_catalog()

__all__ = [
    "ALGORITHMS",
    "ARTMAPAdapterMixin",
    "AlgorithmAdapter",
    "DualVigilanceAdapterMixin",
    "FuzzyARTAdapter",
    "GaussianARTAdapter",
    "HypersphereARTAdapter",
    "ModeSpec",
    "ParameterSpec",
    "PhaseSpec",
    "SearchARTAdapter",
    "StoryLine",
    "load_catalog",
]
