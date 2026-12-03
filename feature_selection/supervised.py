"""Supervised feature selectors: MI, mRMR, AUC, IV, Permutation, Shadow (Boruta-lite), L1, RFE."""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    RFECV,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .metrics import compute_iv, detect_leakage_candidates

TaskType = Literal["classification", "regression"]
SupervisedMethod = Literal[
    "mutual_info",
    "mrmr",
    "univariate_auc",
    "iv",
    "permutation",
    "shadow",
    "l1",
    "rfe",
]


def _make_l1_logistic(random_state: int) -> LogisticRegression:
    """Create L1-penalized LogisticRegression compatible with sklearn 1.2..1.8+."""
    parts = sklearn.__version__.split(".")
    major, minor = int(parts[0]), int(parts[1])
    if (major, minor) >= (1, 8):
        return LogisticRegression(
            l1_ratio=1.0,
            solver="liblinear",
            max_iter=1000,
            random_state=random_state,
        )
    return LogisticRegression(
        penalty="l1",
        solver="liblinear",
        max_iter=1000,
        random_state=random_state,
    )


def _prepare_numeric_matrix(X: pd.DataFrame) -> np.ndarray:
    """Convert mixed numeric/categorical DataFrame into a finite float matrix for scoring."""
    cols = []
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(arr)
            fill = float(np.median(arr[finite])) if finite.any() else 0.0
            arr = np.where(finite, arr, fill)
            cols.append(arr)
        else:
            codes, _ = pd.factorize(s.astype("object").where(s.notna(), "__MISSING__"), sort=True)
            cols.append(codes.astype(float))
    return np.column_stack(cols)


class SupervisedFeatureSelector(TransformerMixin, BaseEstimator):
    """Target-aware, leak-free feature selector supporting multiple ML paradigms.

    Parameters
    ----------
    task : {"classification", "regression"}, default="classification"
        Supervised learning task type.
    method : {"mutual_info", "mrmr", "univariate_auc", "iv", "permutation", "shadow", "l1", "rfe"}
        Feature scoring and selection algorithm:
        - ``"mutual_info"``: non-linear mutual information filter.
        - ``"mrmr"``: Minimum Redundancy Maximum Relevance (MI relevance / Spearman redundancy).
        - ``"univariate_auc"``: single-feature ROC-AUC for binary classification.
        - ``"iv"``: Information Value (WoE/IV) for binary classification.
        - ``"permutation"``: out-of-fold validation permutation importance.
        - ``"shadow"``: Boruta-lite shadow-feature test against shuffled noise copies.
        - ``"l1"``: L1-penalized linear model (LogisticRegression L1 / LassoCV).
        - ``"rfe"``: Recursive Feature Elimination with Cross-Validation (RFECV).
    k : int, optional
        Exact number of top features to keep (overrides method natural cutoff).
    top_fraction : float, optional
        Fraction of features in ``(0, 1]`` to keep (if ``k`` is None).
    min_score : float, optional
        Minimum score threshold to retain features (if ``k`` and ``top_fraction`` are None).
    cv : int, default=3
        Number of CV folds for ``permutation`` and ``rfe``.
    n_shadow_runs : int, default=5
        Number of randomized shadow-feature runs for ``method="shadow"``.
    shadow_percentile : float, default=95.0
        Shadow importance percentile threshold that real features must exceed.
    leakage_threshold : float, optional, default=0.98
        Threshold for flagging suspicious single-feature leakage in ``leakage_warnings_``.
        Set to ``None`` to disable leakage screening.
    estimator : BaseEstimator, optional
        Custom scikit-learn estimator for ``permutation``, ``shadow``, or ``rfe``.
    random_state : int, default=42
        Random seed for reproducibility.
    """

    def __init__(
        self,
        *,
        task: TaskType = "classification",
        method: SupervisedMethod = "mrmr",
        k: Optional[int] = None,
        top_fraction: Optional[float] = None,
        min_score: Optional[float] = None,
        cv: int = 3,
        n_shadow_runs: int = 5,
        shadow_percentile: float = 95.0,
        leakage_threshold: Optional[float] = 0.98,
        estimator: Optional[BaseEstimator] = None,
        random_state: int = 42,
    ) -> None:
        self.task = task
        self.method = method
        self.k = k
        self.top_fraction = top_fraction
        self.min_score = min_score
        self.cv = cv
        self.n_shadow_runs = n_shadow_runs
        self.shadow_percentile = shadow_percentile
        self.leakage_threshold = leakage_threshold
        self.estimator = estimator
        self.random_state = random_state

    def _validate_inputs(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if X.empty:
            raise ValueError("X must have at least one row and one column.")
        if not X.columns.is_unique or not all(isinstance(c, str) for c in X.columns):
            raise ValueError("X must have unique string column names.")
        if y is None:
            raise ValueError("SupervisedFeatureSelector requires target y in fit(X, y).")
        y_arr = pd.Series(y).to_numpy()
        if len(y_arr) != len(X):
            raise ValueError("X and y must have the same number of rows.")
        if pd.isna(y_arr).any():
            raise ValueError("y must not contain NaN values.")
        if self.task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'.")
        valid_methods = (
            "mutual_info",
            "mrmr",
            "univariate_auc",
            "iv",
            "permutation",
            "shadow",
            "l1",
            "rfe",
        )
        if self.method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}.")
        if self.k is not None and self.k < 1:
            raise ValueError("k must be >= 1.")
        if self.top_fraction is not None and not (0.0 < self.top_fraction <= 1.0):
            raise ValueError("top_fraction must be in (0, 1].")
        if self.cv < 2:
            raise ValueError("cv must be >= 2.")
        return y_arr

    def _default_estimator(self, seed: int) -> BaseEstimator:
        if self.estimator is not None:
            est = clone(self.estimator)
            if hasattr(est, "random_state"):
                est.set_params(random_state=seed)
            return est
        if self.task == "classification":
            return RandomForestClassifier(
                n_estimators=60,
                max_depth=8,
                random_state=seed,
                n_jobs=1,
            )
        return RandomForestRegressor(
            n_estimators=60,
            max_depth=8,
            random_state=seed,
            n_jobs=1,
        )

    def _get_cv_splitter(self, y_arr: np.ndarray):
        if self.task == "classification":
            _, counts = np.unique(y_arr, return_counts=True)
            n_splits = max(2, min(self.cv, int(counts.min())))
            return StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.random_state
            )
        n_splits = max(2, min(self.cv, len(y_arr)))
        return KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

    def _score_mutual_info(self, X_mat: np.ndarray, y_arr: np.ndarray) -> np.ndarray:
        if self.task == "classification":
            return mutual_info_classif(X_mat, y_arr, random_state=self.random_state)
        return mutual_info_regression(X_mat, y_arr, random_state=self.random_state)

    def _run_mrmr(
        self, X_mat: np.ndarray, y_arr: np.ndarray, cols: List[str]
    ) -> Tuple[pd.Series, List[str]]:
        rel = self._score_mutual_info(X_mat, y_arr)
        corr_df = (
            pd.DataFrame(X_mat, columns=cols)
            .corr(method="spearman")
            .abs()
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        np.fill_diagonal(corr_df, 1.0)

        n_feat = len(cols)
        target_k = self._resolve_k(n_feat, default_k=n_feat)
        selected_idx: List[int] = []
        remaining = list(range(n_feat))
        mrmr_scores = np.zeros(n_feat, dtype=float)

        for step in range(n_feat):
            best_i = remaining[0]
            best_val = -np.inf
            for i in remaining:
                if step == 0:
                    val = float(rel[i])
                else:
                    redundancy = float(np.mean(corr_df[i, selected_idx]))
                    val = float(rel[i]) / (redundancy + 0.05)
                if val > best_val:
                    best_val = val
                    best_i = i
            selected_idx.append(best_i)
            remaining.remove(best_i)
            mrmr_scores[best_i] = best_val

        ordered_cols = [cols[i] for i in selected_idx]
        scores = pd.Series(mrmr_scores, index=cols, dtype=float)
        # Preserve mRMR selection order for top-k
        if self.k is not None or self.top_fraction is not None:
            chosen = ordered_cols[:target_k]
        elif self.min_score is not None:
            chosen = [c for c in ordered_cols if scores[c] >= self.min_score]
        else:
            chosen = [c for c in ordered_cols if rel[cols.index(c)] > 0.0]
        return scores, chosen

    def _run_permutation(
        self, X_mat: np.ndarray, y_arr: np.ndarray, cols: List[str]
    ) -> pd.Series:
        splitter = self._get_cv_splitter(y_arr)
        n_feat = len(cols)
        imp_accum = np.zeros(n_feat, dtype=float)
        n_folds = 0
        for fold_idx, (tr_idx, val_idx) in enumerate(splitter.split(X_mat, y_arr)):
            est = self._default_estimator(self.random_state + fold_idx)
            est.fit(X_mat[tr_idx], y_arr[tr_idx])
            perm = permutation_importance(
                est,
                X_mat[val_idx],
                y_arr[val_idx],
                n_repeats=5,
                random_state=self.random_state + fold_idx,
                n_jobs=1,
            )
            imp_accum += perm.importances_mean
            n_folds += 1
        return pd.Series(imp_accum / max(n_folds, 1), index=cols, dtype=float)

    def _run_shadow(
        self, X_mat: np.ndarray, y_arr: np.ndarray, cols: List[str]
    ) -> Tuple[pd.Series, float]:
        n_samples, n_feat = X_mat.shape
        real_imp = np.zeros((self.n_shadow_runs, n_feat), dtype=float)
        shadow_imp_all: List[np.ndarray] = []

        for run in range(self.n_shadow_runs):
            rng = np.random.default_rng(self.random_state + run)
            shadow = np.empty_like(X_mat)
            for j in range(n_feat):
                shadow[:, j] = X_mat[rng.permutation(n_samples), j]
            X_aug = np.hstack([X_mat, shadow])
            est = self._default_estimator(self.random_state + 100 + run)
            est.fit(X_aug, y_arr)
            if hasattr(est, "feature_importances_"):
                imps = np.asarray(est.feature_importances_, dtype=float)
            elif hasattr(est, "coef_"):
                imps = np.mean(np.abs(np.atleast_2d(est.coef_)), axis=0)
            else:
                raise ValueError(
                    "Estimator for shadow selection must expose feature_importances_ or coef_."
                )
            real_imp[run] = imps[:n_feat]
            shadow_imp_all.append(imps[n_feat:])

        mean_real = real_imp.mean(axis=0)
        shadow_flat = np.concatenate(shadow_imp_all)
        threshold = float(np.percentile(shadow_flat, self.shadow_percentile))
        return pd.Series(mean_real, index=cols, dtype=float), threshold

    def _run_l1(
        self, X_mat: np.ndarray, y_arr: np.ndarray, cols: List[str]
    ) -> pd.Series:
        X_scaled = StandardScaler().fit_transform(X_mat)
        if self.task == "classification":
            model = _make_l1_logistic(self.random_state)
            model.fit(X_scaled, y_arr)
            coefs = np.mean(np.abs(np.atleast_2d(model.coef_)), axis=0)
        else:
            model = LassoCV(
                cv=min(self.cv, max(2, len(y_arr) // 2)),
                random_state=self.random_state,
                max_iter=2000,
            )
            model.fit(X_scaled, y_arr)
            coefs = np.abs(np.asarray(model.coef_, dtype=float))
        return pd.Series(coefs, index=cols, dtype=float)

    def _run_rfe(
        self, X_mat: np.ndarray, y_arr: np.ndarray, cols: List[str]
    ) -> Tuple[pd.Series, List[str]]:
        splitter = self._get_cv_splitter(y_arr)
        est = self._default_estimator(self.random_state)
        rfecv = RFECV(estimator=est, step=1, cv=splitter, min_features_to_select=1)
        rfecv.fit(X_mat, y_arr)
        # Higher score = better (1 / ranking_ so rank 1 -> score 1.0)
        scores = pd.Series(1.0 / rfecv.ranking_.astype(float), index=cols, dtype=float)
        natural_selected = [c for c, keep in zip(cols, rfecv.support_) if keep]
        return scores, natural_selected

    def _resolve_k(self, n_feat: int, default_k: Optional[int] = None) -> int:
        if self.k is not None:
            return min(int(self.k), n_feat)
        if self.top_fraction is not None:
            return max(1, min(n_feat, int(math.ceil(n_feat * self.top_fraction))))
        return default_k if default_k is not None else n_feat

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "SupervisedFeatureSelector":
        """Fit supervised feature scoring and selection rules on training data."""
        y_arr = self._validate_inputs(X, y)
        cols = list(X.columns)
        X_mat = _prepare_numeric_matrix(X)
        n_feat = len(cols)

        # Optional target leakage diagnostic screening
        self.leakage_warnings_: Dict[str, float] = {}
        if self.leakage_threshold is not None:
            leak_df = detect_leakage_candidates(
                X, y_arr, task=self.task, threshold=self.leakage_threshold
            )
            flagged = leak_df.loc[leak_df["is_suspicious"]]
            self.leakage_warnings_ = {
                str(r["feature"]): float(r["score"]) for _, r in flagged.iterrows()
            }

        self.shadow_threshold_: Optional[float] = None
        natural_selected: Optional[List[str]] = None

        if self.method == "mutual_info":
            scores = pd.Series(self._score_mutual_info(X_mat, y_arr), index=cols, dtype=float)
            default_min = 1e-12
        elif self.method == "mrmr":
            scores, natural_selected = self._run_mrmr(X_mat, y_arr, cols)
            default_min = 0.0
        elif self.method == "univariate_auc":
            if self.task != "classification" or len(np.unique(y_arr)) != 2:
                raise ValueError("method='univariate_auc' requires binary classification.")
            y_bin = (y_arr == np.unique(y_arr)[-1]).astype(int)
            auc_scores = {}
            for j, c in enumerate(cols):
                vals = X_mat[:, j]
                if np.unique(vals).size <= 1:
                    auc_scores[c] = 0.5
                else:
                    auc = float(roc_auc_score(y_bin, vals))
                    auc_scores[c] = max(auc, 1.0 - auc)
            scores = pd.Series(auc_scores, dtype=float)
            default_min = 0.55
        elif self.method == "iv":
            if self.task != "classification" or len(np.unique(y_arr)) != 2:
                raise ValueError("method='iv' requires binary classification.")
            iv_df = compute_iv(X, y_arr)
            scores = iv_df.set_index("feature")["iv"].reindex(cols).astype(float)
            default_min = 0.02
        elif self.method == "permutation":
            scores = self._run_permutation(X_mat, y_arr, cols)
            default_min = 0.0
        elif self.method == "shadow":
            scores, shadow_thr = self._run_shadow(X_mat, y_arr, cols)
            self.shadow_threshold_ = shadow_thr
            natural_selected = [c for c in cols if float(scores[c]) > shadow_thr]
            default_min = shadow_thr
        elif self.method == "l1":
            scores = self._run_l1(X_mat, y_arr, cols)
            natural_selected = [c for c in cols if float(scores[c]) > 1e-8]
            default_min = 1e-8
        elif self.method == "rfe":
            scores, natural_selected = self._run_rfe(X_mat, y_arr, cols)
            default_min = 1.0
        else:
            raise ValueError(f"Unsupported method: {self.method!r}")

        ordered_by_score = scores.sort_values(ascending=False, kind="mergesort").index.tolist()

        if self.method == "mrmr" and natural_selected is not None:
            chosen_set = set(natural_selected)
        elif self.k is not None or self.top_fraction is not None:
            target_k = self._resolve_k(n_feat)
            chosen_set = set(ordered_by_score[:target_k])
        elif self.min_score is not None:
            chosen_set = {c for c in cols if float(scores[c]) >= self.min_score}
        elif natural_selected is not None:
            chosen_set = set(natural_selected)
        else:
            chosen_set = {c for c in cols if float(scores[c]) > default_min}

        # Always retain at least the highest-scoring feature to avoid empty downstream pipeline
        if not chosen_set:
            chosen_set = {ordered_by_score[0]}

        # Preserve original training column order
        selected = [c for c in cols if c in chosen_set]
        dropped = {
            c: f"{self.method}_score:{float(scores[c]):.4f}"
            for c in cols
            if c not in chosen_set
        }

        self.feature_names_in_ = X.columns.to_numpy(dtype=object, copy=True)
        self.n_features_in_ = X.shape[1]
        self.scores_ = scores.sort_values(ascending=False, kind="mergesort")
        self.selected_features_: Tuple[str, ...] = tuple(selected)
        self.dropped_features_: Dict[str, str] = dropped
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Select the fitted columns from X while preserving index."""
        check_is_fitted(self, "selected_features_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        missing = [c for c in self.selected_features_ if c not in X.columns]
        if missing:
            raise ValueError(f"Missing selected columns: {missing}")
        return X.loc[:, list(self.selected_features_)].copy()

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "selected_features_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_.")
        return np.asarray(self.selected_features_, dtype=object)

    def get_ranking(self) -> pd.DataFrame:
        """Return a ranked summary DataFrame with scores, selection status, and leakage flag."""
        check_is_fitted(self, "scores_")
        selected_set = set(self.selected_features_)
        rows = []
        for rank, (feat, score) in enumerate(self.scores_.items(), start=1):
            rows.append(
                {
                    "rank": rank,
                    "feature": feat,
                    "score": float(score),
                    "selected": feat in selected_set,
                    "leakage_warning": feat in self.leakage_warnings_,
                }
            )
        return pd.DataFrame(rows)
