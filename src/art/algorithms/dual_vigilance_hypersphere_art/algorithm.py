from __future__ import annotations

from art.algorithms.dual_vigilance import DualVigilanceMixin
from art.algorithms.dual_vigilance_hypersphere_art.parameters import DualVigilanceHypersphereARTParameters
from art.algorithms.hypersphere_art.algorithm import HypersphereART


class DualVigilanceHypersphereART(DualVigilanceMixin, HypersphereART):
    """Dual Vigilance Hypersphere ART.

    Hypersphere ART whose spheres are grouped into clusters (see
    DualVigilanceMixin), the dual vigilance scheme of Brito da Silva,
    Elnabarawy & Wunsch (2019) applied to Hypersphere ART.
    """

    parameters_class = DualVigilanceHypersphereARTParameters
