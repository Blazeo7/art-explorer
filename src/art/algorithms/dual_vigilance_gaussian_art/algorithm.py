from __future__ import annotations

from art.algorithms.dual_vigilance import DualVigilanceMixin
from art.algorithms.dual_vigilance_gaussian_art.parameters import DualVigilanceGaussianARTParameters
from art.algorithms.gaussian_art.algorithm import GaussianART


class DualVigilanceGaussianART(DualVigilanceMixin, GaussianART):
    """Dual Vigilance Gaussian ART.

    Gaussian ART whose Gaussians are grouped into clusters (see
    DualVigilanceMixin), the dual vigilance scheme of Brito da Silva,
    Elnabarawy & Wunsch (2019) applied to Gaussian ART.
    """

    parameters_class = DualVigilanceGaussianARTParameters
