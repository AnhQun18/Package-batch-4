"""Unit tests for the feature_selection package."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_selection import (
    ConsensusFeatureSelector,
    DriftFeatureSelector,
    FeatureSelector,
    SupervisedFeatureSelector,
    compute_iv,
    compute_psi,
    compute_psi_report,
    compute_vif,
    detect_leakage_candidates,
)


def _make_synthetic_dataset(n: int = 240, seed: int = 42):
    rng = np.random.default_rng(seed)
    x_strong = rng.normal(0.0, 1.0, size=n)
    x_strong_corr = x_strong * 0.99 + rng.normal(0.0, 0.05, size=n)
    x_medium = rng.normal(0.0, 1.0, size=n)
    x_noise_1 = rng.normal(0.0, 1.0, size=n)
    x_noise_2 = rng.normal(0.0, 1.0, size=n)
    x_quasi = np.zeros(n, dtype=float)
    x_quasi[0] = 1.0
    x_const = np.ones(n, dtype=float)

    logits = 2.2 * x_strong + 1.0 * x_medium + rng.normal(0.0, 0.4, size=n)
    y_cls = (logits > np.median(logits)).astype(int)
    y_reg = 3.0 * x_strong - 1.5 * x_medium + rng.normal(0.0, 0.3, size=n)

    X = pd.DataFrame(
        {
            "customer_id": np.arange(n),
            "x_strong": x_strong,
            "x_strong_copy": x_strong.copy(),
            "x_strong_corr": x_strong_corr,
            "x_medium": x_medium,
            "x_noise_1": x_noise_1,
            "x_noise_2": x_noise_2,
            "x_quasi": x_quasi,
            "x_const": x_const,
            "x_all_missing": np.nan,
            "cat_signal": np.where(y_cls == 1, "VIP", "Normal"),
        }
    )
    return X, y_cls, y_reg


def test_unsupervised_feature_selector_hygiene_corr_and_vif() -> None:
    X, y_cls, _ = _make_synthetic_dataset()
    # Build a collinear linear combination for VIF test
    X["x_combo"] = 0.5 * X["x_strong"] + 0.5 * X["x_medium"]

    sel = FeatureSelector(
        exclude=["customer_id"],
        max_missing=0.5,
        max_dominant_ratio=0.99,
        max_correlation=0.90,
        correlation_method="spearman",
        keep_strategy="target_corr",
        max_vif=10.0,
    )
    X_out = sel.fit_transform(X, y_cls)

    assert "customer_id" not in X_out.columns
    assert "x_all_missing" not in X_out.columns
    assert "x_const" not in X_out.columns
    assert "x_quasi" not in X_out.columns
    assert "x_strong_copy" not in X_out.columns
    # Either x_strong or x_strong_corr kept, not both
    assert ("x_strong" in X_out.columns) ^ ("x_strong_corr" in X_out.columns)
    # Exact linear combo dropped by VIF
    assert len(sel.dropped_features_) >= 6
    report = sel.get_report()
    assert set(report["status"]) == {"kept", "dropped"}


def test_metrics_iv_vif_psi_and_leakage() -> None:
    X, y_cls, _ = _make_synthetic_dataset()
    X_clean = X.drop(columns=["customer_id", "x_all_missing", "x_const", "x_strong_copy"])

    iv_df = compute_iv(X_clean, y_cls)
    assert iv_df.iloc[0]["feature"] in ("cat_signal", "x_strong", "x_strong_corr")
    assert (iv_df["iv"] >= 0.0).all()

    vif_df = compute_vif(X_clean)
    assert vif_df.iloc[0]["vif"] > 10.0

    leak_df = detect_leakage_candidates(X_clean, y_cls, task="classification", threshold=0.95)
    assert "cat_signal" in leak_df.loc[leak_df["is_suspicious"], "feature"].tolist()

    # PSI: identical -> ~0, shifted -> high
    psi_same = compute_psi(X_clean["x_strong"], X_clean["x_strong"])
    psi_shifted = compute_psi(X_clean["x_strong"], X_clean["x_strong"] + 3.0)
    assert psi_same < 1e-4
    assert psi_shifted > 0.5

    X_oot = X_clean.copy()
    X_oot["x_noise_1"] = X_oot["x_noise_1"] + 4.0
    psi_rep = compute_psi_report(X_clean, X_oot)
    assert psi_rep.iloc[0]["feature"] == "x_noise_1"
    assert psi_rep.iloc[0]["status"] == "high_drift"


@pytest.mark.parametrize(
    "method",
    ["mutual_info", "mrmr", "univariate_auc", "iv", "permutation", "shadow", "l1", "rfe"],
)
def test_supervised_selector_classification_methods(method: str) -> None:
    X, y_cls, _ = _make_synthetic_dataset(n=200)
    X_num = X[["x_strong", "x_medium", "x_noise_1", "x_noise_2"]].copy()

    sel = SupervisedFeatureSelector(
        task="classification",
        method=method,
        k=2 if method in ("mutual_info", "mrmr", "univariate_auc", "iv", "permutation") else None,
        cv=3,
        n_shadow_runs=3,
        random_state=42,
    )
    X_sel = sel.fit_transform(X_num, y_cls)
    assert "x_strong" in X_sel.columns
    assert 1 <= X_sel.shape[1] <= 4
    ranking = sel.get_ranking()
    assert list(ranking.columns) == ["rank", "feature", "score", "selected", "leakage_warning"]


@pytest.mark.parametrize("method", ["mutual_info", "mrmr", "permutation", "shadow", "l1", "rfe"])
def test_supervised_selector_regression_methods(method: str) -> None:
    X, _, y_reg = _make_synthetic_dataset(n=200)
    X_num = X[["x_strong", "x_medium", "x_noise_1", "x_noise_2"]].copy()

    sel = SupervisedFeatureSelector(
        task="regression",
        method=method,
        k=2 if method in ("mutual_info", "mrmr", "permutation") else None,
        cv=3,
        n_shadow_runs=3,
        random_state=42,
    )
    X_sel = sel.fit_transform(X_num, y_reg)
    assert "x_strong" in X_sel.columns
    assert X_sel.shape[0] == len(X_num)


def test_drift_and_consensus_selectors_and_pipeline() -> None:
    X, y_cls, _ = _make_synthetic_dataset(n=200)
    X_num = X[["x_strong", "x_medium", "x_noise_1", "x_noise_2"]].copy()

    # Drift selector with explicit X_oot
    X_oot = X_num.copy()
    X_oot["x_noise_2"] = X_oot["x_noise_2"] + 5.0
    drift_sel = DriftFeatureSelector(max_psi=0.25)
    X_stable = drift_sel.fit_transform(X_num, X_oot=X_oot)
    assert "x_noise_2" not in X_stable.columns
    assert "x_strong" in X_stable.columns
    assert not drift_sel.get_drift_report().empty

    # Consensus selector across methods and folds
    cons = ConsensusFeatureSelector(
        task="classification",
        methods=("mutual_info", "mrmr", "shadow"),
        k=2,
        min_vote_ratio=0.6,
        cv_folds=2,
        random_state=42,
    )
    X_cons = cons.fit_transform(X_num, y_cls)
    assert "x_strong" in X_cons.columns
    assert "vote_ratio" in cons.get_vote_report().columns

    # End-to-end sklearn Pipeline compatibility
    pipe = Pipeline(
        [
            ("hygiene", FeatureSelector(max_dominant_ratio=0.99, max_correlation=0.95)),
            ("select", SupervisedFeatureSelector(method="mrmr", k=2)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression()),
        ]
    )
    pipe.fit(X_num, y_cls)
    preds = pipe.predict(X_num)
    assert preds.shape == (len(X_num),)
