"""Registry of the ART algorithms the GUI offers.

To add an algorithm (e.g. Fuzzy ARTMAP), implement it as a `BaseART` in
`art.algorithms`, write an `AlgorithmAdapter` for it here (variants using the
choice / vigilance / reset search can extend `SearchARTAdapter`) and append an
instance to `ALGORITHMS`. It then appears in the algorithm selector.
"""

from gui.algorithms.base import AlgorithmAdapter, ParameterSpec, PhaseSpec, StoryLine
from gui.algorithms.dual_vigilance_fuzzy_art import DualVigilanceFuzzyARTAdapter
from gui.algorithms.dual_vigilance_gaussian_art import DualVigilanceGaussianARTAdapter
from gui.algorithms.dual_vigilance_hypersphere_art import DualVigilanceHypersphereARTAdapter
from gui.algorithms.fuzzy_art import FuzzyARTAdapter
from gui.algorithms.gaussian_art import GaussianARTAdapter
from gui.algorithms.hypersphere_art import HypersphereARTAdapter
from gui.algorithms.search import SearchARTAdapter

ALGORITHMS: tuple[AlgorithmAdapter, ...] = (
    FuzzyARTAdapter(),
    DualVigilanceFuzzyARTAdapter(),
    HypersphereARTAdapter(),
    DualVigilanceHypersphereARTAdapter(),
    GaussianARTAdapter(),
    DualVigilanceGaussianARTAdapter(),
)

__all__ = [
    "ALGORITHMS",
    "AlgorithmAdapter",
    "DualVigilanceFuzzyARTAdapter",
    "DualVigilanceGaussianARTAdapter",
    "DualVigilanceHypersphereARTAdapter",
    "FuzzyARTAdapter",
    "GaussianARTAdapter",
    "HypersphereARTAdapter",
    "ParameterSpec",
    "PhaseSpec",
    "SearchARTAdapter",
    "StoryLine",
]
