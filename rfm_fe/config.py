"""Configuration models for RFM feature engineering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence, Tuple, Union

import pandas as pd

NegativeAmountStrategy = Literal["keep", "clip_zero", "drop", "separate"]
ScalerType = Literal["standard", "minmax", "robust"]


@dataclass
class RFMConfig:
    """Configuration for :class:`rfm_fe.RFMFeatureEngineer`.

    Parameters
    ----------
    customer_col : str
        Column name identifying each customer/entity.
    date_col : str
        Column name containing transaction timestamps/dates.
    amount_col : str
        Column name containing transaction monetary values.
    transaction_col : str, optional
        Column name identifying unique orders/transactions. When provided,
        frequency is computed as the number of unique transactions rather than
        raw row count, and order/basket-level statistics are enabled.
    category_col : str, optional
        Optional categorical column (e.g., product category or channel) used
        to compute customer diversity, HHI concentration, Shannon entropy, and
        recent category novelty.
    quantity_col : str, optional
        Optional numeric column containing item quantities per row/order.
    discount_col : str, optional
        Optional numeric column containing discount values per row/order.
    reference_date : str or pd.Timestamp, optional
        Snapshot date used to compute recency, tenure, rolling windows, and
        exponential decay. If None, it is learned during ``fit()`` as
        ``max(date_col) + 1 day``. Transactions strictly after ``reference_date``
        are excluded to prevent temporal data leakage.
    windows : Sequence[int], default=(30, 90, 180, 365)
        Rolling lookback windows (in days) relative to ``reference_date``.
    decay_half_lives : Sequence[int], default=(30, 90)
        Half-life periods (in days) for exponentially decayed frequency and
        monetary features: weight = ``2 ** (-days_ago / half_life)``.
    n_quantiles : int, default=5
        Number of quantile buckets for R, F, and M scores (e.g. 5 -> scores 1..5).
    rfm_weights : Tuple[float, float, float], default=(1.0, 1.0, 1.0)
        Weights for ``(R, F, M)`` when computing ``rfm_score_weighted``.
    handle_negative_amount : {"keep", "clip_zero", "drop", "separate"}, default="keep"
        How to handle negative monetary values (e.g., refunds/returns):
        - ``"keep"``: keep all rows as-is.
        - ``"clip_zero"``: clip negative values to 0.0.
        - ``"drop"``: drop rows with negative amounts.
        - ``"separate"``: compute main RFM on non-negative rows and add
          dedicated refund features (``refund_count``, ``refund_amount_sum``,
          ``refund_rate``, ``refund_monetary_ratio``, ``net_monetary_sum``,
          ``has_refund``, ``refund_count_recent``).
    include_windows : bool, default=True
        Whether to generate multi-window RFM, velocity, and recent-vs-prior
        disjoint bucket ratio features.
    include_decay : bool, default=True
        Whether to generate exponentially decayed RFM features.
    include_interpurchase : bool, default=True
        Whether to generate inter-purchase time (cadence, regularity, burstiness)
        features.
    include_trends : bool, default=True
        Whether to generate churn-hazard/overdue ratios, recent activity shares,
        order-amount slope, and monetary IQR features.
    include_temporal : bool, default=True
        Whether to generate calendar/behavioral habit features.
    include_cyclical_temporal : bool, default=True
        Whether to include sin/cos cyclical time encodings, habit concentration,
        payday ratio, and active-month streaks inside temporal features.
    include_basket : bool, default=True
        Whether to generate order-level basket, quantity, and discount features
        when ``transaction_col``, ``quantity_col``, or ``discount_col`` is given.
    include_ratios : bool, default=True
        Whether to generate RFM interaction, ratio, and distribution-shape features.
    include_scores : bool, default=True
        Whether to generate leak-free quantile R, F, M scores (bin edges
        learned in ``fit()`` and reused in ``transform()``).
    include_percentile_ranks : bool, default=True
        Whether to generate continuous leak-free percentile ranks (``r_pct``,
        ``f_pct``, ``m_pct`` in ``[0, 1]``) learned from training distributions.
    include_segment_label : bool, default=False
        Whether to include a human-readable ``rfm_segment`` string column.
        Disabled by default so the output is 100% numeric for any ML model.
    encode_segment : bool, default=False
        Whether to one-hot encode ``rfm_segment`` into numeric binary columns.
    clip_quantiles : Tuple[float, float], optional
        Optional ``(low_q, high_q)`` pair (e.g. ``(0.01, 0.99)``) to Winsorize
        continuous numeric features using bounds learned strictly in ``fit()``.
    log_transform : bool, default=False
        Whether to apply signed log1p transform ``sign(x) * log1p(|x|)`` to
        continuous skewed features (helpful for linear models, distance-based
        models, and neural networks).
    scaler : {"standard", "minmax", "robust"}, optional
        Optional scikit-learn scaler fitted on training customer features and
        applied in ``transform()``. Leave ``None`` for tree-based models.
    fillna_value : float, default=0.0
        Value used to fill remaining NaN/inf values in numeric features so the
        resulting DataFrame is immediately usable by any model.
    return_customer_col : bool, default=True
        If True, ``customer_col`` is returned as the first column (reset index).
        If False, ``customer_col`` is set as the DataFrame index.
    """

    customer_col: str = "customer_id"
    date_col: str = "order_date"
    amount_col: str = "amount"
    transaction_col: Optional[str] = None
    category_col: Optional[str] = None
    quantity_col: Optional[str] = None
    discount_col: Optional[str] = None
    reference_date: Optional[Union[str, pd.Timestamp]] = None
    windows: Sequence[int] = field(default_factory=lambda: (30, 90, 180, 365))
    decay_half_lives: Sequence[int] = field(default_factory=lambda: (30, 90))
    n_quantiles: int = 5
    rfm_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    handle_negative_amount: NegativeAmountStrategy = "keep"
    include_windows: bool = True
    include_decay: bool = True
    include_interpurchase: bool = True
    include_trends: bool = True
    include_temporal: bool = True
    include_cyclical_temporal: bool = True
    include_basket: bool = True
    include_ratios: bool = True
    include_scores: bool = True
    include_percentile_ranks: bool = True
    include_segment_label: bool = False
    encode_segment: bool = False
    clip_quantiles: Optional[Tuple[float, float]] = None
    log_transform: bool = False
    scaler: Optional[ScalerType] = None
    fillna_value: float = 0.0
    return_customer_col: bool = True

    def __post_init__(self) -> None:
        self.windows = tuple(sorted({int(w) for w in self.windows if int(w) > 0}))
        self.decay_half_lives = tuple(
            sorted({int(h) for h in self.decay_half_lives if int(h) > 0})
        )
        if self.n_quantiles < 2:
            raise ValueError("n_quantiles must be at least 2.")
        if len(self.rfm_weights) != 3:
            raise ValueError("rfm_weights must be a 3-tuple of (w_r, w_f, w_m).")
        if self.handle_negative_amount not in ("keep", "clip_zero", "drop", "separate"):
            raise ValueError(
                f"Invalid handle_negative_amount: {self.handle_negative_amount!r}."
            )
        if self.scaler not in (None, "standard", "minmax", "robust"):
            raise ValueError(f"Invalid scaler: {self.scaler!r}.")
        if self.clip_quantiles is not None:
            if len(self.clip_quantiles) != 2:
                raise ValueError("clip_quantiles must be a 2-tuple of (low_q, high_q).")
            low_q, high_q = float(self.clip_quantiles[0]), float(self.clip_quantiles[1])
            if not (0.0 <= low_q < high_q <= 1.0):
                raise ValueError(
                    "clip_quantiles must satisfy 0.0 <= low_q < high_q <= 1.0."
                )
            self.clip_quantiles = (low_q, high_q)
