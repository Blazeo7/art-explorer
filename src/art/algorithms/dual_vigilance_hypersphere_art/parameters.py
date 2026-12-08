from __future__ import annotations

from dataclasses import dataclass

from art.algorithms.dual_vigilance import validate_lower_vigilance
from art.algorithms.hypersphere_art.parameters import HypersphereARTParameters


@dataclass(frozen=True)
class DualVigilanceHypersphereARTParameters(HypersphereARTParameters):
    """Hypersphere ART parameters plus a lower vigilance.

    `rho` is the upper vigilance ρ_ub (join and learn a category); `rho_lb` is
    the lower vigilance (only add a new category to the candidate's cluster).
    """

    rho: float = 0.9      # upper vigilance ρ_ub
    rho_lb: float = 0.8   # lower vigilance ρ_lb, in [0, rho]

    def __post_init__(self) -> None:
        super().__post_init__()
        validate_lower_vigilance(self.rho, self.rho_lb)
