from __future__ import annotations

from dataclasses import dataclass

from art.algorithms.fuzzy_art.parameters import FuzzyARTParameters


@dataclass(frozen=True)
class DualVigilanceFuzzyARTParameters(FuzzyARTParameters):
    """Fuzzy ART parameters plus a lower vigilance.

    `rho` is the upper vigilance ρ_ub (join and learn a category); `rho_lb` is
    the lower vigilance (only add a new category to the candidate's cluster).
    """

    rho: float = 0.9      # upper vigilance ρ_ub
    rho_lb: float = 0.8   # lower vigilance ρ_lb, in [0, rho]

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 <= self.rho_lb <= self.rho:
            raise ValueError(f"rho_lb must be in [0, rho] = [0, {self.rho}], got {self.rho_lb}")
