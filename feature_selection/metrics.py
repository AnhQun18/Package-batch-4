"""Diagnostic metrics for feature selection: IV, VIF, PSI, and leakage detection."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _validate_dataframe(X: pd.DataFrame) -> None:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if X.empty:
        raise ValueError("X must have at least one row and one column.")
    if not X.columns.is_unique or not all(isinstance(c, str) for c in X.columns):
        raise ValueError("X must have unique string column names.")


def compute_iv(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> pd.DataFrame:
    """Compute Information Value (IV) for each feature against a binary target.

    Supports both numeric (quantile-binned) and categorical/boolean columns.
    """
    _validate_dataframe(X)
    y_arr = pd.Series(y).to_numpy()
    unique_y = np.unique(y_arr[~pd.isna(y_arr)])
    if len(unique_y) != 2:
        raise ValueError("compute_iv requires a binary target y with exactly 2 classes.")

    pos_label = unique_y[-1]
    y_bin = (y_arr == pos_label).astype(int)
    total_pos = float(y_bin.sum())
    total_neg = float((1 - y_bin).sum())

    rows = []
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            vals = pd.to_numeric(s, errors="coerce")
            finite = vals.dropna()
            if finite.nunique() <= 1:
                binned = pd.Series("single", index=s.index, dtype="object")
                binned = binned.where(vals.notna(), "__MISSING__")
            else:
                probs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
                edges = np.unique(np.quantile(finite.to_numpy(dtype=float), probs))
                bins = np.digitize(vals.to_numpy(dtype=float), edges, right=True)
                binned = pd.Series(bins.astype(str), index=s.index, dtype="object")
                binned = binned.where(vals.notna(), "__MISSING__")
        else:
            binned = s.astype("object").where(s.notna(), "__MISSING__").astype(str)

        tmp = pd.DataFrame({"bin": binned.to_numpy(), "y": y_bin})
        grp = tmp.groupby("bin", sort=False)["y"].agg(["sum", "count"])
        pos = grp["sum"].to_numpy(dtype=float)
        neg = (grp["count"] - grp["sum"]).to_numpy(dtype=float)

        dist_pos = np.clip(pos / max(total_pos, 1.0), eps, None)
        dist_neg = np.clip(neg / max(total_neg, 1.0), eps, None)
        iv = float(np.sum((dist_pos - dist_neg) * np.log(dist_pos / dist_neg)))

        if iv < 0.02:
            strength = "useless"
        elif iv < 0.1:
            strength = "weak"
        elif iv < 0.3:
            strength = "medium"
        elif iv <= 0.5:
            strength = "strong"
        else:
            strength = "very_strong_or_suspicious"

        rows.append({"feature": col, "iv": iv, "strength": strength})

    return (
        pd.DataFrame(rows)
        .sort_values("iv", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) for numeric columns in X."""
    _validate_dataframe(X)
    num_cols = [
        c
        for c in X.columns
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])
    ]
    if not num_cols:
        return pd.DataFrame(columns=["feature", "vif"])

    mat = X[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    # Impute non-finite entries with column median (0 if all non-finite)
    for j in range(mat.shape[1]):
        col_vals = mat[:, j]
        finite_mask = np.isfinite(col_vals)
        fill = float(np.median(col_vals[finite_mask])) if finite_mask.any() else 0.0
        col_vals[~finite_mask] = fill
        mat[:, j] = col_vals

    n_rows, n_cols = mat.shape
    if n_cols == 1:
        return pd.DataFrame({"feature": num_cols, "vif": [1.0]})

    # Standardize columns for numerical stability
    means = mat.mean(axis=0)
    stds = mat.std(axis=0)
    rows = []
    for j, col in enumerate(num_cols):
        if stds[j] <= 1e-12:
            rows.append({"feature": col, "vif": np.inf})
            continue
        other_idx = [i for i in range(n_cols) if i != j and stds[i] > 1e-12]
        if not other_idx:
            rows.append({"feature": col, "vif": 1.0})
            continue

        y_j = (mat[:, j] - means[j]) / stds[j]
        X_other = (mat[:, other_idx] - means[other_idx]) / stds[other_idx]
        design = np.column_stack([np.ones(n_rows, dtype=float), X_other])
        coef, *_ = np.linalg.lstsq(design, y_j, rcond=None)
        pred = design @ coef
        ss_res = float(np.sum((y_j - pred) ** 2))
        ss_tot = float(np.sum((y_j - y_j.mean()) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
        vif = float(np.inf) if r2 >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2))
        rows.append({"feature": col, "vif": vif})

    return (
        pd.DataFrame(rows)
        .sort_values("vif", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


def compute_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between train (expected) and OOT (actual)."""
    exp_s = pd.Series(expected)
    act_s = pd.Series(actual)
    if len(exp_s) == 0 or len(act_s) == 0:
        raise ValueError("expected and actual must both be non-empty.")

    is_num = (
        pd.api.types.is_numeric_dtype(exp_s)
        and pd.api.types.is_numeric_dtype(act_s)
        and not pd.api.types.is_bool_dtype(exp_s)
        and not pd.api.types.is_bool_dtype(act_s)
    )

    if is_num:
        exp_num = pd.to_numeric(exp_s, errors="coerce")
        act_num = pd.to_numeric(act_s, errors="coerce")
        finite_exp = exp_num.to_numpy(dtype=float)
        finite_exp = finite_exp[np.isfinite(finite_exp)]
        if finite_exp.size == 0 or np.unique(finite_exp).size <= 1:
            exp_bin = exp_num.isna().map({True: "__MISSING__", False: "__CONST__"})
            act_bin = act_num.isna().map({True: "__MISSING__", False: "__CONST__"})
        else:
            probs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
            edges = np.unique(np.quantile(finite_exp, probs))
            e_idx = np.digitize(exp_num.to_numpy(dtype=float), edges, right=True)
            a_idx = np.digitize(act_num.to_numpy(dtype=float), edges, right=True)
            exp_bin = pd.Series(e_idx.astype(str), index=exp_s.index).where(
                exp_num.notna(), "__MISSING__"
            )
            act_bin = pd.Series(a_idx.astype(str), index=act_s.index).where(
                act_num.notna(), "__MISSING__"
            )
    else:
        exp_bin = exp_s.astype("object").where(exp_s.notna(), "__MISSING__").astype(str)
        act_bin = act_s.astype("object").where(act_s.notna(), "__MISSING__").astype(str)

    exp_dist = exp_bin.value_counts(normalize=True)
    act_dist = act_bin.value_counts(normalize=True)
    all_cats = exp_dist.index.union(act_dist.index)

    e_p = np.clip(exp_dist.reindex(all_cats, fill_value=0.0).to_numpy(dtype=float), eps, None)
    a_p = np.clip(act_dist.reindex(all_cats, fill_value=0.0).to_numpy(dtype=float), eps, None)
    return float(np.sum((a_p - e_p) * np.log(a_p / e_p)))


def compute_psi_report(
    X_train: pd.DataFrame,
    X_oot: pd.DataFrame,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute a PSI drift report across all common columns in X_train and X_oot."""
    _validate_dataframe(X_train)
    _validate_dataframe(X_oot)
    common = [c for c in X_train.columns if c in X_oot.columns]
    if not common:
        raise ValueError("X_train and X_oot have no columns in common.")

    rows = []
    for col in common:
        psi_val = compute_psi(X_train[col], X_oot[col], n_bins=n_bins)
        if psi_val < 0.1:
            status = "stable"
        elif psi_val < 0.25:
            status = "moderate_drift"
        else:
            status = "high_drift"
        rows.append({"feature": col, "psi": psi_val, "status": status})

    return (
        pd.DataFrame(rows)
        .sort_values("psi", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


def detect_leakage_candidates(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    task: Literal["classification", "regression"] = "classification",
    threshold: float = 0.98,
) -> pd.DataFrame:
    """Flag features with abnormally high single-feature predictive power (possible leakage)."""
    _validate_dataframe(X)
    y_s = pd.Series(y).reset_index(drop=True)
    if len(y_s) != len(X):
        raise ValueError("X and y must have the same number of rows.")

    is_binary = task == "classification" and y_s.dropna().nunique() == 2
    rows = []

    for col in X.columns:
        s = X[col].reset_index(drop=True)
        valid = s.notna() & y_s.notna()
        if valid.sum() < 5:
            continue
        sv = s.loc[valid]
        yv = y_s.loc[valid]

        if pd.api.types.is_numeric_dtype(sv) and not pd.api.types.is_bool_dtype(sv):
            num = pd.to_numeric(sv, errors="coerce")
            if num.nunique() <= 1:
                continue
            if is_binary:
                y_bin = (yv == sorted(yv.unique())[-1]).astype(int)
                auc = float(roc_auc_score(y_bin, num))
                score = max(auc, 1.0 - auc)
                metric = "univariate_auc"
            else:
                corr = abs(float(num.corr(pd.to_numeric(yv, errors="coerce"), method="spearman")))
                score = corr if np.isfinite(corr) else 0.0
                metric = "abs_spearman"
        else:
            # Categorical: map each level to mean target (for diagnostic screening only)
            if is_binary:
                y_bin = (yv == sorted(yv.unique())[-1]).astype(int)
                encoded = sv.astype(str).map(y_bin.groupby(sv.astype(str)).mean())
                if encoded.nunique() <= 1:
                    continue
                auc = float(roc_auc_score(y_bin, encoded))
                score = max(auc, 1.0 - auc)
                metric = "category_univariate_auc"
            else:
                y_num = pd.to_numeric(yv, errors="coerce")
                encoded = sv.astype(str).map(y_num.groupby(sv.astype(str)).mean())
                if encoded.nunique() <= 1:
                    continue
                corr = abs(float(encoded.corr(y_num, method="spearman")))
                score = corr if np.isfinite(corr) else 0.0
                metric = "category_abs_spearman"

        rows.append(
            {
                "feature": col,
                "metric": metric,
                "score": score,
                "is_suspicious": bool(score >= threshold),
            }
        )

    if not rows:
        return pd.DataFrame(columns=["feature", "metric", "score", "is_suspicious"])

    return (
        pd.DataFrame(rows)
        .sort_values("score", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
