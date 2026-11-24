"""Registry of the ART algorithms the GUI offers.

To add an algorithm (e.g. Fuzzy ARTMAP), implement it as a `BaseART` in
`art.algorithms`, write an `AlgorithmAdapter` for it here and append an
instance to `ALGORITHMS`. It then appears in the algorithm selector.
"""

from gui.algorithms.base import AlgorithmAdapter, ParameterSpec, PhaseSpec, StoryLine
from gui.algorithms.fuzzy_art import FuzzyARTAdapter

ALGORITHMS: tuple[AlgorithmAdapter, ...] = (FuzzyARTAdapter(),)

__all__ = ["ALGORITHMS", "AlgorithmAdapter", "FuzzyARTAdapter", "ParameterSpec", "PhaseSpec", "StoryLine"]
