"""rfm_fe: Dataset-agnostic & model-agnostic RFM feature engineering."""

from .config import RFMConfig
from .engineer import RFMFeatureEngineer, engineer_rfm_features
from .features import (
    compute_base_rfm,
    compute_basket_features,
    compute_category_features,
    compute_decay_features,
    compute_interpurchase_features,
    compute_ratios,
    compute_refund_features,
    compute_temporal_features,
    compute_trend_and_overdue_features,
    compute_window_features,
)

__all__ = [
    "RFMConfig",
    "RFMFeatureEngineer",
    "engineer_rfm_features",
    "compute_base_rfm",
    "compute_ratios",
    "compute_window_features",
    "compute_decay_features",
    "compute_interpurchase_features",
    "compute_trend_and_overdue_features",
    "compute_temporal_features",
    "compute_basket_features",
    "compute_category_features",
    "compute_refund_features",
]

__version__ = "0.2.0"
