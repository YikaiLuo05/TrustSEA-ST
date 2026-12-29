"""TrustSEA-ST supplemental code package."""

from .config import (
    BiologicalPriorScaffoldConfig,
    CalibrationConfig,
    EvidenceAllocationConfig,
    TrainingLossConfig,
    TrustSEAConfig,
)

__all__ = [
    "BiologicalPriorScaffoldConfig",
    "CalibrationConfig",
    "EvidenceAllocationConfig",
    "TrainingLossConfig",
    "TrustSEAConfig",
    "TrustSEAST",
]


def __getattr__(name):
    if name == "TrustSEAST":
        from .model import TrustSEAST

        return TrustSEAST
    raise AttributeError(name)
