"""Every extended variant: a mixin applied to a base algorithm, with its own defaults.

A variant needs no module of its own. `dual_vigilance()` and `artmap()` build
the class and derive its parameters (and state) from the base's; add a line
here to offer another combination. The parameter classes are exported under
their own names as well.
"""

from art.algorithms.artmap import artmap
from art.algorithms.dual_vigilance import dual_vigilance
from art.algorithms.fuzzy import FuzzyART
from art.algorithms.gaussian import GaussianART
from art.algorithms.hypersphere import HypersphereART

DualVigilanceFuzzyART = dual_vigilance(FuzzyART, rho=0.9, rho_lb=0.8)
DualVigilanceHypersphereART = dual_vigilance(HypersphereART, rho=0.9, rho_lb=0.8)
DualVigilanceGaussianART = dual_vigilance(GaussianART, rho=0.1, rho_lb=0.01)

FuzzyARTMAP = artmap(FuzzyART, rho=0.0)
HypersphereARTMAP = artmap(HypersphereART, rho=0.0)
GaussianARTMAP = artmap(GaussianART, rho=0.01)

DualVigilanceFuzzyARTParameters = DualVigilanceFuzzyART.parameters_class
DualVigilanceHypersphereARTParameters = DualVigilanceHypersphereART.parameters_class
DualVigilanceGaussianARTParameters = DualVigilanceGaussianART.parameters_class
FuzzyARTMAPParameters = FuzzyARTMAP.parameters_class
HypersphereARTMAPParameters = HypersphereARTMAP.parameters_class
GaussianARTMAPParameters = GaussianARTMAP.parameters_class
