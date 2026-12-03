"""Stability-aware and temporal drift-aware feature selectors."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.validation import check_is_fitted

from .metrics import compute_psi
from .supervised import SupervisedFeatureSelector, SupervisedMethod, TaskType


class DriftFeatureSelector(TransformerMixin, BaseEstimator):
    """Filter out features whose distribution drifts excessively over time (PSI).

    Can be fitted either by passing an out-of-time DataFrame ``X_oot`` directly
    to ``fit(X_train, X_oot=X_oot)`` or by specifying ``time_col`` so ``X`` is
    split chronologically into train vs recent periods automatically.
    """

    def __init__(
        self,
        *,
        max_psi: float = 0.25,
        n_bins: int = 10,
        exclude: Sequence[str] = (),
        time_col: Optional[str] = None,
        split_ratio: float = 0.7,
    ) -> None:
        self.max_psi = max_psi
        self.n_bins = n_bins
        self.exclude = exclude
        self.time_col = time_col
        self.split_ratio = split_ratio

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
        *,
        X_oot: Optional[pd.DataFrame] = None,
    ) -> "DriftFeatureSelector":
        """Compute PSI per feature and drop columns exceeding max_psi."""
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("X must be a non-empty pandas DataFrame.")
        if self.max_psi <= 0:
            raise ValueError("max_psi must be > 0.")

        if X_oot is not None:
            if not isinstance(X_oot, pd.DataFrame) or X_oot.empty:
                raise ValueError("X_oot must be a non-empty pandas DataFrame.")
            ref_df = X
            cur_df = X_oot
            feature_cols = [c for c in X.columns if c in X_oot.columns]
        elif self.time_col is not None:
            if self.time_col not in X.columns:
                raise ValueError(f"time_col {self.time_col!r} not found in X.")
            ordered = X.sort_values(self.time_col, kind="mergesort")
            split_idx = max(1, min(len(ordered) - 1, int(len(ordered) * self.split_ratio)))
            ref_df = ordered.iloc[:split_idx]
            cur_df = ordered.iloc[split_idx:]
            feature_cols = [c for c in X.columns if c != self.time_col]
        else:
            raise ValueError(
                "Provide either X_oot to fit(X, X_oot=...) or set time_col on init."
            )

        excluded = set(self.exclude)
        psi_scores: Dict[str, float] = {}
        selected: List[str] = []
        dropped: Dict[str, str] = {}

        for col in feature_cols:
            if col in excluded:
                dropped[col] = "excluded"
                continue
            psi_val = compute_psi(ref_df[col], cur_df[col], n_bins=self.n_bins)
            psi_scores[col] = psi_val
            if psi_val > self.max_psi:
                dropped[col] = f"high_drift_psi:{psi_val:.4f}"
            else:
                selected.append(col)

        if not selected:
            raise ValueError("No features remain after drift filtering.")

        self.feature_names_in_ = X.columns.to_numpy(dtype=object, copy=True)
        self.n_features_in_ = X.shape[1]
        self.psi_scores_ = pd.Series(psi_scores, dtype=float).sort_values(
            ascending=False, kind="mergesort"
        )
        self.selected_features_: Tuple[str, ...] = tuple(selected)
        self.dropped_features_: Dict[str, str] = dropped
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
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

    def get_drift_report(self) -> pd.DataFrame:
        """Return a sorted DataFrame with PSI score, drift status, and keep/drop decision."""
        check_is_fitted(self, "psi_scores_")
        selected_set = set(self.selected_features_)
        rows = []
        for col, psi_val in self.psi_scores_.items():
            if psi_val < 0.1:
                drift_level = "stable"
            elif psi_val < 0.25:
                drift_level = "moderate_drift"
            else:
                drift_level = "high_drift"
            rows.append(
                {
                    "feature": col,
                    "psi": float(psi_val),
                    "drift_level": drift_level,
                    "selected": col in selected_set,
                }
            )
        return pd.DataFrame(rows)


class ConsensusFeatureSelector(TransformerMixin, BaseEstimator):
    """Select features via multi-method and/or multi-fold consensus voting.

    Combines multiple supervised selection paradigms (e.g. ``mutual_info``,
    ``mrmr``, ``shadow``, ``l1``) optionally repeated across CV folds, keeping
    only features whose selection vote ratio meets ``min_vote_ratio``.
    """

    def __init__(
        self,
        *,
        task: TaskType = "classification",
        methods: Sequence[SupervisedMethod] = ("mutual_info", "mrmr", "shadow"),
        k: Optional[int] = None,
        top_fraction: Optional[float] = 0.5,
        min_vote_ratio: float = 0.6,
        cv_folds: int = 1,
        random_state: int = 42,
    ) -> None:
        self.task = task
        self.methods = methods
        self.k = k
        self.top_fraction = top_fraction
        self.min_vote_ratio = min_vote_ratio
        self.cv_folds = cv_folds
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "ConsensusFeatureSelector":
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("X must be a non-empty pandas DataFrame.")
        if y is None:
            raise ValueError("ConsensusFeatureSelector requires target y.")
        if not self.methods:
            raise ValueError("methods must contain at least one method name.")
        if not (0.0 < self.min_vote_ratio <= 1.0):
            raise ValueError("min_vote_ratio must be in (0, 1].")
        if self.cv_folds < 1:
            raise ValueError("cv_folds must be >= 1.")

        y_arr = pd.Series(y).to_numpy()
        cols = list(X.columns)

        if self.cv_folds == 1:
            splits = [(np.arange(len(X)), "full")]
        else:
            if self.task == "classification":
                _, counts = np.unique(y_arr, return_counts=True)
                n_splits = max(2, min(self.cv_folds, int(counts.min())))
                splitter = StratifiedKFold(
                    n_splits=n_splits, shuffle=True, random_state=self.random_state
                )
            else:
                splitter = KFold(
                    n_splits=self.cv_folds, shuffle=True, random_state=self.random_state
                )
            splits = [
                (tr_idx, f"fold{idx + 1}")
                for idx, (tr_idx, _) in enumerate(splitter.split(X, y_arr))
            ]

        vote_cols: Dict[str, List[int]] = {}
        for method in self.methods:
            for fold_i, (tr_idx, tag) in enumerate(splits):
                use_k = self.k
                use_frac = None if method in ("shadow", "rfe", "l1") and self.k is None else self.top_fraction
                sel = SupervisedFeatureSelector(
                    task=self.task,
                    method=method,
                    k=use_k,
                    top_fraction=use_frac,
                    leakage_threshold=None,
                    random_state=self.random_state + fold_i,
                )
                sel.fit(X.iloc[tr_idx], y_arr[tr_idx])
                chosen = set(sel.selected_features_)
                run_name = f"{method}" if self.cv_folds == 1 else f"{method}_{tag}"
                vote_cols[run_name] = [1 if c in chosen else 0 for c in cols]

        vote_matrix = pd.DataFrame(vote_cols, index=cols)
        vote_counts = vote_matrix.sum(axis=1)
        vote_ratio = vote_counts / float(vote_matrix.shape[1])

        selected = [c for c in cols if float(vote_ratio[c]) >= self.min_vote_ratio]
        if not selected:
            best_col = str(vote_ratio.idxmax())
            selected = [best_col]

        selected_set = set(selected)
        dropped = {
            c: f"low_consensus:{float(vote_ratio[c]):.2f}"
            for c in cols
            if c not in selected_set
        }

        self.feature_names_in_ = X.columns.to_numpy(dtype=object, copy=True)
        self.n_features_in_ = X.shape[1]
        self.vote_matrix_ = vote_matrix
        self.vote_counts_ = vote_counts.sort_values(ascending=False, kind="mergesort")
        self.vote_ratio_ = vote_ratio.sort_values(ascending=False, kind="mergesort")
        self.selected_features_: Tuple[str, ...] = tuple(selected)
        self.dropped_features_: Dict[str, str] = dropped
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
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

    def get_vote_report(self) -> pd.DataFrame:
        """Return a summary table of votes per method/fold and final selection status."""
        check_is_fitted(self, "vote_matrix_")
        report = self.vote_matrix_.copy()
        report["votes"] = report.sum(axis=1)
        report["vote_ratio"] = report["votes"] / float(self.vote_matrix_.shape[1])
        report["selected"] = report.index.isin(self.selected_features_)
        return (
            report.sort_values(["vote_ratio", "votes"], ascending=False, kind="mergesort")
            .reset_index()
            .rename(columns={"index": "feature"})
        )
