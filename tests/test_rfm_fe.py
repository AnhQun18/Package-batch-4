"""Comprehensive unit tests for rfm_fe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from rfm_fe import (
    RFMConfig,
    RFMFeatureEngineer,
    compute_basket_features,
    compute_decay_features,
    compute_temporal_features,
    compute_trend_and_overdue_features,
    engineer_rfm_features,
)
from rfm_fe.features import compute_base_rfm
from rfm_fe.validators import validate_and_prepare


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2", "u2", "u3", "u4"],
            "tx_id": ["t1", "t2", "t3", "t4", "t4", "t5", "t6"],
            "tx_date": [
                "2026-01-01 23:00:00",
                "2026-02-01 01:00:00",
                "2026-03-01 23:00:00",
                "2026-02-15 10:00:00",
                "2026-02-15 10:00:00",  # same order t4 (2 line items)
                "2026-03-10 14:00:00",
                "2026-03-20 09:00:00",
            ],
            "price": [100.0, 200.0, 300.0, 50.0, 75.0, -20.0, 400.0],
            "cat": ["A", "B", "A", "C", "C", "A", "B"],
            "qty": [1, 2, 3, 2, 3, 1, 4],
            "disc": [0.0, 20.0, 30.0, 0.0, 0.0, 0.0, 50.0],
        }
    )


def test_one_liner_produces_numeric_model_ready_df(sample_df: pd.DataFrame) -> None:
    feat = engineer_rfm_features(
        sample_df,
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        transaction_col="tx_id",
        category_col="cat",
        reference_date="2026-03-21",
    )
    assert "user_id" in feat.columns
    assert len(feat) == 4

    # u2 has 2 rows but 1 unique tx_id ('t4') -> frequency == 1.0
    u2_freq = feat.loc[feat["user_id"] == "u2", "frequency"].iloc[0]
    assert u2_freq == 1.0

    # All feature columns must be numeric & free of NaN/inf
    feature_cols = [c for c in feat.columns if c != "user_id"]
    for col in feature_cols:
        assert pd.api.types.is_numeric_dtype(feat[col])
        assert not feat[col].isna().any()
        assert np.isfinite(feat[col]).all()


def test_leak_free_fit_transform_consistency(sample_df: pd.DataFrame) -> None:
    train_df = sample_df.iloc[:4].copy()
    test_df = sample_df.iloc[4:].copy()

    fe = RFMFeatureEngineer(
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        reference_date="2026-03-25",
        clip_quantiles=(0.05, 0.95),
        log_transform=True,
        scaler="standard",
        encode_segment=True,
    )
    X_train = fe.fit_transform(train_df)
    X_test = fe.transform(test_df)

    assert list(X_train.columns) == list(X_test.columns)
    assert fe.get_feature_names_out().tolist() == [
        c for c in X_train.columns if c != "user_id"
    ]


def test_handle_negative_amount_separate(sample_df: pd.DataFrame) -> None:
    df = pd.concat(
        [
            sample_df,
            pd.DataFrame(
                {
                    "user_id": ["u3"],
                    "tx_id": ["t7"],
                    "tx_date": ["2026-03-11 10:00:00"],
                    "price": [80.0],
                    "cat": ["A"],
                    "qty": [2],
                    "disc": [0.0],
                }
            ),
        ],
        ignore_index=True,
    )
    feat = engineer_rfm_features(
        df,
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        handle_negative_amount="separate",
        reference_date="2026-03-21",
    )
    u3 = feat.loc[feat["user_id"] == "u3"].iloc[0]
    assert u3["refund_count"] == 1.0
    assert u3["refund_amount_sum"] == 20.0
    assert u3["refund_rate"] == pytest.approx(0.5)
    assert u3["net_monetary_sum"] == pytest.approx(60.0)
    assert u3["refund_monetary_ratio"] == pytest.approx(20.0 / 100.0)
    assert u3["has_refund"] == 1.0
    assert u3["refund_count_recent"] == 1.0


def test_works_with_tree_and_linear_models(sample_df: pd.DataFrame) -> None:
    feat_tree = engineer_rfm_features(
        sample_df,
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        return_customer_col=False,
    )
    y = np.array([1, 0, 1, 0])
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(feat_tree, y)
    assert rf.predict(feat_tree).shape == (4,)

    feat_linear = engineer_rfm_features(
        sample_df,
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        clip_quantiles=(0.05, 0.95),
        log_transform=True,
        scaler="standard",
        return_customer_col=False,
    )
    lr = LogisticRegression(random_state=42).fit(feat_linear, y)
    assert lr.predict(feat_linear).shape == (4,)


def test_out_of_time_transform_and_override(sample_df: pd.DataFrame) -> None:
    train_df = sample_df[sample_df["tx_date"] <= "2026-02-16"].copy()
    future_df = sample_df[sample_df["tx_date"] > "2026-02-16"].copy()

    fe_auto = RFMFeatureEngineer(
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        scaler="standard",
    )
    X_tr = fe_auto.fit_transform(train_df)
    X_te = fe_auto.transform(future_df)
    assert list(X_tr.columns) == list(X_te.columns)
    assert len(X_te) > 0

    fe_fixed = RFMFeatureEngineer(
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        reference_date="2026-02-16",
    )
    fe_fixed.fit(train_df)
    X_te_override = fe_fixed.transform(future_df, reference_date="2026-03-21")
    assert len(X_te_override) > 0


def test_missing_columns_raises_value_error(sample_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Missing required column"):
        engineer_rfm_features(sample_df, customer_col="non_existent")


def test_new_decay_trend_basket_cyclical_and_percentile_features(sample_df: pd.DataFrame) -> None:
    feat = engineer_rfm_features(
        sample_df,
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        transaction_col="tx_id",
        category_col="cat",
        quantity_col="qty",
        discount_col="disc",
        reference_date="2026-03-21",
        decay_half_lives=(30, 90),
        return_customer_col=False,
    )

    # u1 bought 100 -> 200 -> 300 across 3 consecutive months (Jan, Feb, Mar)
    assert feat.loc["u1", "monetary_slope"] == pytest.approx(100.0)
    assert feat.loc["u1", "first_order_amount"] == pytest.approx(100.0)
    assert feat.loc["u1", "last_order_amount"] == pytest.approx(300.0)
    assert feat.loc["u1", "max_consecutive_active_months"] == pytest.approx(3.0)
    assert feat.loc["u1", "recency_to_ipt_ratio"] > 0.0
    assert feat.loc["u1", "decayed_freq_30d"] > 0.0
    assert feat.loc["u1", "decayed_monetary_30d"] > 0.0

    # Circular hour concentration around midnight (23h, 1h, 23h) stays close to 1.0!
    assert feat.loc["u1", "hour_concentration"] > 0.90

    # u2 has 2 line items in 1 order (t4), total qty=5, total amount=125
    assert feat.loc["u2", "items_per_order_mean"] == pytest.approx(2.0)
    assert feat.loc["u2", "quantity_sum"] == pytest.approx(5.0)
    assert feat.loc["u2", "avg_unit_price"] == pytest.approx(25.0)
    assert feat.loc["u2", "promo_order_ratio"] == pytest.approx(0.0)

    # u1 had discount on 2 of 3 orders -> promo_order_ratio == 2/3
    assert feat.loc["u1", "promo_order_ratio"] == pytest.approx(2.0 / 3.0)
    assert feat.loc["u1", "discount_sum"] == pytest.approx(50.0)

    # Category HHI & continuous percentile ranks in [0, 1]
    assert 0.0 < feat.loc["u1", "category_hhi"] <= 1.0
    assert 0.0 <= feat.loc["u1", "r_pct"] <= 1.0
    assert 0.0 <= feat.loc["u1", "f_pct"] <= 1.0
    assert 0.0 <= feat.loc["u1", "m_pct"] <= 1.0


def test_standalone_new_feature_functions(sample_df: pd.DataFrame) -> None:
    cfg = RFMConfig(
        customer_col="user_id",
        date_col="tx_date",
        amount_col="price",
        transaction_col="tx_id",
        quantity_col="qty",
        discount_col="disc",
        reference_date="2026-03-21",
    )
    clean, ref_date, _ = validate_and_prepare(sample_df, cfg)
    base = compute_base_rfm(clean, cfg, ref_date)

    decay = compute_decay_features(clean, cfg, ref_date, base.index)
    trends = compute_trend_and_overdue_features(clean, base, cfg, ref_date, base.index)
    basket = compute_basket_features(clean, cfg, base.index)
    temporal = compute_temporal_features(clean, cfg, base.index, base_df=base)

    assert "decayed_monetary_30d" in decay.columns
    assert "monetary_slope" in trends.columns
    assert "items_per_order_mean" in basket.columns
    assert "max_consecutive_active_months" in temporal.columns
