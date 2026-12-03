"""Core vectorized RFM and behavioral feature computation functions."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import RFMConfig
from .utils import safe_divide


def _build_order_level(df: pd.DataFrame, config: RFMConfig) -> pd.DataFrame:
    """Aggregate transactions to order level when transaction_col is configured."""
    cust = config.customer_col
    date = config.date_col
    amt = config.amount_col
    tx = config.transaction_col

    if tx is not None:
        agg_spec: dict = {
            date: "min",
            amt: "sum",
        }
        if config.quantity_col is not None and config.quantity_col in df.columns:
            agg_spec[config.quantity_col] = "sum"
        if config.discount_col is not None and config.discount_col in df.columns:
            agg_spec[config.discount_col] = "sum"

        grp = df.groupby([cust, tx], sort=False)
        orders = grp.agg(agg_spec)
        orders["line_items"] = grp.size().astype(float)
        orders = orders.reset_index()
        return orders

    cols = [cust, date, amt]
    if config.quantity_col is not None and config.quantity_col in df.columns:
        cols.append(config.quantity_col)
    if config.discount_col is not None and config.discount_col in df.columns:
        cols.append(config.discount_col)
    orders = df[cols].copy()
    orders["line_items"] = 1.0
    return orders


def compute_base_rfm(
    df: pd.DataFrame,
    config: RFMConfig,
    ref_date: pd.Timestamp,
) -> pd.DataFrame:
    """Compute core Recency, Frequency, Monetary, and Tenure features."""
    cust = config.customer_col
    date = config.date_col
    amt = config.amount_col
    tx = config.transaction_col

    grouped = df.groupby(cust, sort=True)

    agg_dict = {
        date: ["min", "max"],
        amt: ["sum", "mean", "std", "min", "max", "median"],
    }
    base = grouped.agg(agg_dict)
    base.columns = [
        "first_purchase_date",
        "last_purchase_date",
        "monetary_sum",
        "monetary_mean",
        "monetary_std",
        "monetary_min",
        "monetary_max",
        "monetary_median",
    ]

    if tx is not None:
        base["frequency"] = grouped[tx].nunique().astype(float)
    else:
        base["frequency"] = grouped[amt].size().astype(float)

    base["recency_days"] = (
        (ref_date - base["last_purchase_date"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)
    base["tenure_days"] = (
        (ref_date - base["first_purchase_date"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)
    base["active_span_days"] = (
        (base["last_purchase_date"] - base["first_purchase_date"]).dt.total_seconds()
        / 86400.0
    ).clip(lower=0.0)

    base = base.drop(columns=["first_purchase_date", "last_purchase_date"])
    base["monetary_std"] = base["monetary_std"].fillna(0.0)
    return base


def compute_ratios(base: pd.DataFrame) -> pd.DataFrame:
    """Compute RFM interaction, ratio, and spending-shape features."""
    out = pd.DataFrame(index=base.index)
    out["avg_order_value"] = safe_divide(base["monetary_sum"], base["frequency"])
    out["monetary_cv"] = safe_divide(base["monetary_std"], base["monetary_mean"])
    out["monetary_range"] = base["monetary_max"] - base["monetary_min"]
    out["monetary_mean_to_median_ratio"] = safe_divide(
        base["monetary_mean"], base["monetary_median"]
    )
    pos_sum = np.where(base["monetary_sum"] > 0.0, base["monetary_sum"], 0.0)
    out["max_order_share"] = pd.Series(
        safe_divide(np.maximum(base["monetary_max"], 0.0), pos_sum),
        index=base.index,
    ).clip(lower=0.0, upper=1.0)
    out["frequency_per_month"] = safe_divide(
        base["frequency"] * 30.0, np.maximum(base["tenure_days"], 1.0)
    )
    out["monetary_per_month"] = safe_divide(
        base["monetary_sum"] * 30.0, np.maximum(base["tenure_days"], 1.0)
    )
    out["recency_to_tenure_ratio"] = safe_divide(
        base["recency_days"], np.maximum(base["tenure_days"], 1.0)
    )
    out["is_repeat_customer"] = (base["frequency"] > 1.0).astype(float)
    return out


def compute_window_features(
    df: pd.DataFrame,
    config: RFMConfig,
    ref_date: pd.Timestamp,
    index: pd.Index,
) -> pd.DataFrame:
    """Compute rolling lookback windows, velocity, and disjoint prior-window ratios."""
    cust = config.customer_col
    date = config.date_col
    amt = config.amount_col
    tx = config.transaction_col

    out = pd.DataFrame(index=index)
    days_ago = (ref_date - df[date]).dt.total_seconds() / 86400.0

    for w in config.windows:
        mask = (days_ago >= 0.0) & (days_ago <= float(w))
        sub = df.loc[mask]
        if sub.empty:
            out[f"freq_{w}d"] = 0.0
            out[f"monetary_sum_{w}d"] = 0.0
            out[f"monetary_mean_{w}d"] = 0.0
            continue

        grp = sub.groupby(cust, sort=False)
        if tx is not None:
            freq_w = grp[tx].nunique().astype(float)
        else:
            freq_w = grp[amt].size().astype(float)

        mon_sum_w = grp[amt].sum().astype(float)
        mon_mean_w = grp[amt].mean().astype(float)

        out[f"freq_{w}d"] = freq_w.reindex(index, fill_value=0.0)
        out[f"monetary_sum_{w}d"] = mon_sum_w.reindex(index, fill_value=0.0)
        out[f"monetary_mean_{w}d"] = mon_mean_w.reindex(index, fill_value=0.0)

    # Disjoint prior-window comparison: [0, w0] vs (w0, 2*w0]
    if len(config.windows) >= 1:
        w0 = config.windows[0]
        prev_mask = (days_ago > float(w0)) & (days_ago <= float(2 * w0))
        prev_sub = df.loc[prev_mask]
        if prev_sub.empty:
            out[f"freq_prev_{w0}d"] = 0.0
            out[f"monetary_sum_prev_{w0}d"] = 0.0
        else:
            pgrp = prev_sub.groupby(cust, sort=False)
            p_freq = (
                pgrp[tx].nunique().astype(float)
                if tx is not None
                else pgrp[amt].size().astype(float)
            )
            p_mon = pgrp[amt].sum().astype(float)
            out[f"freq_prev_{w0}d"] = p_freq.reindex(index, fill_value=0.0)
            out[f"monetary_sum_prev_{w0}d"] = p_mon.reindex(index, fill_value=0.0)

        out[f"freq_recent_vs_prev_{w0}d"] = safe_divide(
            out[f"freq_{w0}d"], out[f"freq_prev_{w0}d"]
        )
        out[f"monetary_recent_vs_prev_{w0}d"] = safe_divide(
            out[f"monetary_sum_{w0}d"], out[f"monetary_sum_prev_{w0}d"]
        )

    # Velocity / trend features comparing shortest vs longest window
    if len(config.windows) >= 2:
        w_short = config.windows[0]
        w_long = config.windows[-1]
        out[f"freq_velocity_{w_short}d_vs_{w_long}d"] = safe_divide(
            out[f"freq_{w_short}d"] * (float(w_long) / float(w_short)),
            out[f"freq_{w_long}d"],
        )
        out[f"monetary_velocity_{w_short}d_vs_{w_long}d"] = safe_divide(
            out[f"monetary_sum_{w_short}d"] * (float(w_long) / float(w_short)),
            out[f"monetary_sum_{w_long}d"],
        )

    return out


def compute_decay_features(
    df: pd.DataFrame,
    config: RFMConfig,
    ref_date: pd.Timestamp,
    index: pd.Index,
) -> pd.DataFrame:
    """Compute exponentially time-decayed frequency, monetary, and AOV features.

    Each order receives weight ``2 ** (-days_ago / half_life)`` so recent
    behavior smoothly dominates without hard window boundary cliffs.
    """
    out = pd.DataFrame(index=index)
    if not config.decay_half_lives:
        return out

    cust = config.customer_col
    date = config.date_col
    amt = config.amount_col

    orders = _build_order_level(df, config)
    days_ago = (
        (ref_date - orders[date]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)
    amounts = orders[amt].to_numpy(dtype=float)

    for h in config.decay_half_lives:
        weights = np.power(2.0, -days_ago.to_numpy(dtype=float) / float(h))
        tmp = pd.DataFrame(
            {
                cust: orders[cust].values,
                "w": weights,
                "wm": weights * amounts,
            }
        )
        grp = tmp.groupby(cust, sort=False)
        d_freq = grp["w"].sum().astype(float).reindex(index, fill_value=0.0)
        d_mon = grp["wm"].sum().astype(float).reindex(index, fill_value=0.0)

        out[f"decayed_freq_{h}d"] = d_freq
        out[f"decayed_monetary_{h}d"] = d_mon
        out[f"decayed_aov_{h}d"] = safe_divide(d_mon, d_freq)

    return out


def compute_interpurchase_features(
    df: pd.DataFrame,
    config: RFMConfig,
    index: pd.Index,
) -> pd.DataFrame:
    """Compute inter-purchase time (IPT) cadence, regularity, and burstiness."""
    cust = config.customer_col
    date = config.date_col
    tx = config.transaction_col

    if tx is not None:
        order_dates = (
            df[[cust, tx, date]]
            .groupby([cust, tx], as_index=False)[date]
            .min()
        )
    else:
        order_dates = df[[cust, date]].copy()

    order_dates = order_dates.sort_values([cust, date], kind="mergesort")
    order_dates["ipt_days"] = (
        order_dates.groupby(cust, sort=False)[date].diff().dt.total_seconds() / 86400.0
    )

    valid_ipt = order_dates.dropna(subset=["ipt_days"])
    out = pd.DataFrame(index=index)

    if valid_ipt.empty:
        out["ipt_mean_days"] = 0.0
        out["ipt_std_days"] = 0.0
        out["ipt_min_days"] = 0.0
        out["ipt_max_days"] = 0.0
        out["ipt_last_days"] = 0.0
        out["ipt_cv"] = 0.0
        out["ipt_burstiness"] = 0.0
        out["ipt_last_to_mean_ratio"] = 0.0
        return out

    grp = valid_ipt.groupby(cust, sort=False)["ipt_days"]
    ipt_mean = grp.mean().reindex(index, fill_value=0.0)
    ipt_std = grp.std().reindex(index, fill_value=0.0).fillna(0.0)
    ipt_min = grp.min().reindex(index, fill_value=0.0)
    ipt_max = grp.max().reindex(index, fill_value=0.0)
    ipt_last = grp.last().reindex(index, fill_value=0.0)

    out["ipt_mean_days"] = ipt_mean
    out["ipt_std_days"] = ipt_std
    out["ipt_min_days"] = ipt_min
    out["ipt_max_days"] = ipt_max
    out["ipt_last_days"] = ipt_last
    out["ipt_cv"] = safe_divide(ipt_std, ipt_mean)
    out["ipt_burstiness"] = safe_divide(ipt_std - ipt_mean, ipt_std + ipt_mean)
    out["ipt_last_to_mean_ratio"] = safe_divide(ipt_last, ipt_mean)
    return out


def compute_trend_and_overdue_features(
    df: pd.DataFrame,
    base_df: pd.DataFrame,
    config: RFMConfig,
    ref_date: pd.Timestamp,
    index: pd.Index,
    ipt_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute churn-hazard overdue signals, spending slope, IQR, and recent shares."""
    cust = config.customer_col
    date = config.date_col
    amt = config.amount_col

    if ipt_df is None:
        ipt_df = compute_interpurchase_features(df, config, index)

    out = pd.DataFrame(index=index)
    is_repeat = base_df["frequency"] > 1.0

    # 1. Churn-hazard / overdue indicators relative to each customer's own cadence
    recency = base_df["recency_days"]
    ipt_mean = ipt_df["ipt_mean_days"]
    ipt_std = ipt_df["ipt_std_days"]

    out["recency_to_ipt_ratio"] = safe_divide(recency, ipt_mean).where(is_repeat, 0.0)
    out["recency_minus_ipt_days"] = (recency - ipt_mean).where(is_repeat, 0.0)
    out["recency_ipt_zscore"] = safe_divide(recency - ipt_mean, ipt_std).where(
        is_repeat, 0.0
    )

    # 2. Order-level spending trajectory (first/last order, OLS slope, IQR)
    orders = _build_order_level(df, config)
    orders = orders.sort_values([cust, date], kind="mergesort").reset_index(drop=True)
    orders["_t"] = orders.groupby(cust, sort=False).cumcount().astype(float)
    orders["_ty"] = orders["_t"] * orders[amt].astype(float)

    ogrp = orders.groupby(cust, sort=False)
    first_amt = ogrp[amt].first().astype(float).reindex(index, fill_value=0.0)
    last_amt = ogrp[amt].last().astype(float).reindex(index, fill_value=0.0)
    aov = safe_divide(base_df["monetary_sum"], base_df["frequency"])

    n_orders = ogrp[amt].size().astype(float).reindex(index, fill_value=0.0)
    sum_y = ogrp[amt].sum().astype(float).reindex(index, fill_value=0.0)
    sum_ty = ogrp["_ty"].sum().astype(float).reindex(index, fill_value=0.0)
    t_mean = (n_orders - 1.0) / 2.0
    denom = n_orders * (n_orders**2 - 1.0) / 12.0
    monetary_slope = safe_divide(sum_ty - t_mean * sum_y, denom)

    q75 = ogrp[amt].quantile(0.75).astype(float).reindex(index, fill_value=0.0)
    q25 = ogrp[amt].quantile(0.25).astype(float).reindex(index, fill_value=0.0)

    out["first_order_amount"] = first_amt
    out["last_order_amount"] = last_amt
    out["last_to_mean_order_ratio"] = safe_divide(last_amt, aov)
    out["monetary_slope"] = monetary_slope
    out["monetary_iqr"] = (q75 - q25).clip(lower=0.0)

    # 3. Recent activity concentration (share of total lifetime activity in shortest window)
    w0 = config.windows[0] if config.windows else 30
    days_ago = (ref_date - orders[date]).dt.total_seconds() / 86400.0
    recent = orders.loc[(days_ago >= 0.0) & (days_ago <= float(w0))]
    if recent.empty:
        recent_freq = pd.Series(0.0, index=index)
        recent_mon = pd.Series(0.0, index=index)
    else:
        rgrp = recent.groupby(cust, sort=False)
        recent_freq = rgrp[amt].size().astype(float).reindex(index, fill_value=0.0)
        recent_mon = rgrp[amt].sum().astype(float).reindex(index, fill_value=0.0)

    out["freq_share_recent"] = safe_divide(recent_freq, base_df["frequency"]).clip(
        lower=0.0, upper=1.0
    )
    pos_mon = np.where(base_df["monetary_sum"] > 0.0, base_df["monetary_sum"], 0.0)
    out["monetary_share_recent"] = pd.Series(
        safe_divide(np.maximum(recent_mon, 0.0), pos_mon), index=index
    ).clip(lower=0.0, upper=1.0)

    return out


def compute_temporal_features(
    df: pd.DataFrame,
    config: RFMConfig,
    index: pd.Index,
    base_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute calendar, cyclical habit concentration, and active-month streak features."""
    cust = config.customer_col
    date = config.date_col
    dt = df[date].dt

    hour = dt.hour.astype(float)
    dow = dt.dayofweek.astype(float)
    day = dt.day
    month_int = dt.year * 12 + dt.month

    temp = pd.DataFrame(
        {
            cust: df[cust],
            "is_weekend": (dow >= 5).astype(float),
            "hour": hour,
            "year_month": dt.to_period("M"),
            "month_int": month_int,
            "cal_date": dt.normalize(),
            "is_payday": ((day <= 5) | (day >= 25)).astype(float),
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            "dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
        }
    )

    grp = temp.groupby(cust, sort=False)
    out = pd.DataFrame(index=index)
    out["weekend_purchase_ratio"] = grp["is_weekend"].mean().reindex(index, fill_value=0.0)
    out["preferred_hour_mean"] = grp["hour"].mean().reindex(index, fill_value=0.0)
    active_months = (
        grp["year_month"].nunique().astype(float).reindex(index, fill_value=0.0)
    )
    out["active_months_count"] = active_months

    if config.include_cyclical_temporal:
        h_sin = grp["hour_sin"].mean().reindex(index, fill_value=0.0)
        h_cos = grp["hour_cos"].mean().reindex(index, fill_value=0.0)
        d_sin = grp["dow_sin"].mean().reindex(index, fill_value=0.0)
        d_cos = grp["dow_cos"].mean().reindex(index, fill_value=0.0)

        out["hour_sin_mean"] = h_sin
        out["hour_cos_mean"] = h_cos
        out["hour_concentration"] = np.sqrt(h_sin**2 + h_cos**2).clip(0.0, 1.0)
        out["dow_sin_mean"] = d_sin
        out["dow_cos_mean"] = d_cos
        out["dow_concentration"] = np.sqrt(d_sin**2 + d_cos**2).clip(0.0, 1.0)
        out["payday_purchase_ratio"] = (
            grp["is_payday"].mean().reindex(index, fill_value=0.0)
        )
        out["active_days_nunique"] = (
            grp["cal_date"].nunique().astype(float).reindex(index, fill_value=0.0)
        )

        # Max consecutive active calendar months per customer (fully vectorized)
        uniq_m = (
            temp[[cust, "month_int"]]
            .drop_duplicates()
            .sort_values([cust, "month_int"], kind="mergesort")
        )
        m_diff = uniq_m.groupby(cust, sort=False)["month_int"].diff()
        run_id = (m_diff != 1).cumsum()
        max_streak = (
            uniq_m.groupby([cust, run_id], sort=False)
            .size()
            .groupby(level=0)
            .max()
            .astype(float)
        )
        out["max_consecutive_active_months"] = max_streak.reindex(index, fill_value=0.0)

        if base_df is not None and "tenure_days" in base_df.columns:
            tenure_months = np.maximum(np.ceil(base_df["tenure_days"] / 30.0), 1.0)
        else:
            m_span = (
                (grp["month_int"].max() - grp["month_int"].min() + 1)
                .astype(float)
                .reindex(index, fill_value=1.0)
            )
            tenure_months = np.maximum(m_span, 1.0)
        out["active_months_ratio"] = safe_divide(active_months, tenure_months).clip(
            lower=0.0, upper=1.0
        )

    return out


def compute_basket_features(
    df: pd.DataFrame,
    config: RFMConfig,
    index: pd.Index,
) -> pd.DataFrame:
    """Compute order/basket-level, quantity, and discount features when columns exist."""
    out = pd.DataFrame(index=index)
    has_tx = config.transaction_col is not None
    has_qty = config.quantity_col is not None and config.quantity_col in df.columns
    has_disc = config.discount_col is not None and config.discount_col in df.columns
    if not (has_tx or has_qty or has_disc):
        return out

    cust = config.customer_col
    amt = config.amount_col
    orders = _build_order_level(df, config)
    ogrp = orders.groupby(cust, sort=False)

    if has_tx:
        out["total_line_items"] = (
            ogrp["line_items"].sum().astype(float).reindex(index, fill_value=0.0)
        )
        out["items_per_order_mean"] = (
            ogrp["line_items"].mean().astype(float).reindex(index, fill_value=0.0)
        )
        out["items_per_order_max"] = (
            ogrp["line_items"].max().astype(float).reindex(index, fill_value=0.0)
        )
        out["order_amount_std"] = (
            ogrp[amt].std().astype(float).reindex(index, fill_value=0.0).fillna(0.0)
        )
        out["order_amount_max"] = (
            ogrp[amt].max().astype(float).reindex(index, fill_value=0.0)
        )
        out["order_amount_median"] = (
            ogrp[amt].median().astype(float).reindex(index, fill_value=0.0)
        )

    if has_qty:
        qcol = config.quantity_col
        qty_sum = ogrp[qcol].sum().astype(float).reindex(index, fill_value=0.0)
        qty_mean = ogrp[qcol].mean().astype(float).reindex(index, fill_value=0.0)
        mon_sum = ogrp[amt].sum().astype(float).reindex(index, fill_value=0.0)
        out["quantity_sum"] = qty_sum
        out["quantity_mean_per_order"] = qty_mean
        out["avg_unit_price"] = safe_divide(mon_sum, qty_sum)

    if has_disc:
        dcol = config.discount_col
        disc_vals = orders[dcol].fillna(0.0).abs()
        orders_disc = pd.DataFrame(
            {
                cust: orders[cust].values,
                "disc": disc_vals.to_numpy(dtype=float),
                "has_promo": (disc_vals > 0.0).astype(float).to_numpy(),
            }
        )
        dgrp = orders_disc.groupby(cust, sort=False)
        disc_sum = dgrp["disc"].sum().astype(float).reindex(index, fill_value=0.0)
        promo_ratio = dgrp["has_promo"].mean().astype(float).reindex(index, fill_value=0.0)
        mon_sum = ogrp[amt].sum().astype(float).reindex(index, fill_value=0.0)

        out["discount_sum"] = disc_sum
        out["discount_rate_mean"] = safe_divide(
            disc_sum, np.maximum(mon_sum, 0.0) + disc_sum
        ).clip(lower=0.0, upper=1.0)
        out["promo_order_ratio"] = promo_ratio

    return out


def compute_category_features(
    df: pd.DataFrame,
    config: RFMConfig,
    index: pd.Index,
    ref_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compute category diversity, HHI concentration, monetary share, and novelty."""
    cust = config.customer_col
    cat = config.category_col
    amt = config.amount_col
    date = config.date_col
    if cat is None:
        return pd.DataFrame(index=index)

    sub = df[[cust, cat, amt, date]].dropna(subset=[cat])
    out = pd.DataFrame(index=index)
    if sub.empty:
        out["category_nunique"] = 0.0
        out["category_top_share"] = 0.0
        out["category_entropy"] = 0.0
        out["category_hhi"] = 0.0
        out["category_monetary_top_share"] = 0.0
        out["category_monetary_hhi"] = 0.0
        out["recent_category_novelty_ratio"] = 0.0
        return out

    counts = sub.groupby([cust, cat], sort=False).size()
    totals = counts.groupby(level=0).transform("sum")
    probs = counts / totals

    nunique = counts.groupby(level=0).size().astype(float)
    top_share = probs.groupby(level=0).max().astype(float)
    entropy = (-(probs * np.log2(probs)).groupby(level=0).sum().astype(float)) + 0.0
    hhi = (probs**2).groupby(level=0).sum().astype(float)

    out["category_nunique"] = nunique.reindex(index, fill_value=0.0)
    out["category_top_share"] = top_share.reindex(index, fill_value=0.0)
    out["category_entropy"] = entropy.reindex(index, fill_value=0.0)
    out["category_hhi"] = hhi.reindex(index, fill_value=0.0)

    # Monetary-weighted category concentration
    pos_amt = sub[amt].clip(lower=0.0)
    mon_by_cat = pos_amt.groupby([sub[cust], sub[cat]], sort=False).sum()
    mon_tot = mon_by_cat.groupby(level=0).transform("sum")
    mon_probs = safe_divide(mon_by_cat, mon_tot)
    mon_top_share = mon_probs.groupby(level=0).max().astype(float)
    mon_hhi = (mon_probs**2).groupby(level=0).sum().astype(float)

    out["category_monetary_top_share"] = mon_top_share.reindex(index, fill_value=0.0)
    out["category_monetary_hhi"] = mon_hhi.reindex(index, fill_value=0.0)

    # Recent category novelty: share of categories bought in [0, w0] never bought before
    eff_ref = ref_date if ref_date is not None else sub[date].max()
    w0 = config.windows[0] if config.windows else 30
    days_ago = (eff_ref - sub[date]).dt.total_seconds() / 86400.0
    recent_pairs = sub.loc[(days_ago >= 0.0) & (days_ago <= float(w0)), [cust, cat]].drop_duplicates()
    prior_pairs = sub.loc[days_ago > float(w0), [cust, cat]].drop_duplicates()

    if recent_pairs.empty:
        out["recent_category_novelty_ratio"] = 0.0
    else:
        prior_pairs = prior_pairs.assign(_seen_before=1.0)
        merged = recent_pairs.merge(prior_pairs, on=[cust, cat], how="left")
        merged["_is_new"] = merged["_seen_before"].isna().astype(float)
        novelty = merged.groupby(cust, sort=False)["_is_new"].mean().astype(float)
        out["recent_category_novelty_ratio"] = novelty.reindex(index, fill_value=0.0)

    return out


def compute_refund_features(
    refund_df: Optional[pd.DataFrame],
    base_df: pd.DataFrame,
    config: RFMConfig,
    index: pd.Index,
    ref_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compute refund/return features when handle_negative_amount='separate'."""
    out = pd.DataFrame(index=index)
    if refund_df is None or refund_df.empty:
        out["refund_count"] = 0.0
        out["refund_amount_sum"] = 0.0
        out["refund_rate"] = 0.0
        out["refund_monetary_ratio"] = 0.0
        out["net_monetary_sum"] = base_df["monetary_sum"].reindex(index, fill_value=0.0)
        out["has_refund"] = 0.0
        out["refund_count_recent"] = 0.0
        return out

    cust = config.customer_col
    amt = config.amount_col
    date = config.date_col
    grp = refund_df.groupby(cust, sort=False)[amt]

    ref_count = grp.size().astype(float).reindex(index, fill_value=0.0)
    ref_sum = grp.sum().abs().astype(float).reindex(index, fill_value=0.0)
    total_events = base_df["frequency"] + ref_count
    pos_mon = np.maximum(base_df["monetary_sum"].reindex(index, fill_value=0.0), 0.0)

    out["refund_count"] = ref_count
    out["refund_amount_sum"] = ref_sum
    out["refund_rate"] = safe_divide(ref_count, total_events)
    out["refund_monetary_ratio"] = safe_divide(ref_sum, pos_mon + ref_sum).clip(0.0, 1.0)
    out["net_monetary_sum"] = base_df["monetary_sum"].reindex(index, fill_value=0.0) - ref_sum
    out["has_refund"] = (ref_count > 0.0).astype(float)

    w0 = config.windows[0] if config.windows else 30
    eff_ref = ref_date if ref_date is not None else refund_df[date].max()
    r_days_ago = (eff_ref - refund_df[date]).dt.total_seconds() / 86400.0
    recent_ref = refund_df.loc[(r_days_ago >= 0.0) & (r_days_ago <= float(w0))]
    if recent_ref.empty:
        out["refund_count_recent"] = 0.0
    else:
        out["refund_count_recent"] = (
            recent_ref.groupby(cust, sort=False).size().astype(float).reindex(index, fill_value=0.0)
        )
    return out
