"""Multi-stage feature selection & diagnostic utilities for pandas DataFrames."""

from .metrics import (
    compute_iv,
    compute_psi,
    compute_psi_report,
    compute_vif,
    detect_leakage_candidates,
)
from .selector import FeatureSelector
from .stability import ConsensusFeatureSelector, DriftFeatureSelector
from .supervised import SupervisedFeatureSelector

__all__ = [
    "FeatureSelector",
    "SupervisedFeatureSelector",
    "DriftFeatureSelector",
    "ConsensusFeatureSelector",
    "compute_iv",
    "compute_vif",
    "compute_psi",
    "compute_psi_report",
    "detect_leakage_candidates",
]
