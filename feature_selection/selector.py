"""Unsupervised and collinearity-aware feature filtering for pandas DataFrames."""

from __future__ import annotations

from numbers import Real
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering
from sklearn.utils.validation import check_is_fitted

from .metrics import compute_vif

CorrelationMethod = Literal["spearman", "pearson"]
KeepStrategy = Literal["first", "min_missing", "max_variance", "target_corr"]


class FeatureSelector(TransformerMixin, BaseEstimator):
    """Learn which columns to keep using training data alone.

    Stage 0 (always active):
    - Drops columns in ``exclude``.
    - Drops all-missing columns and columns exceeding ``max_missing``.
    - Drops constant columns (``nunique(dropna=False) == 1``).
    - Drops exact duplicate columns (and optionally cross-dtype numeric duplicates).

    Stage 1 (opt-in unsupervised & collinearity pruning):
    - ``max_dominant_ratio``: drops quasi-constant numeric/categorical columns.
    - ``min_variance``: drops low-variance numeric columns.
    - ``max_correlation``: groups highly correlated numeric columns via average-linkage
      hierarchical clustering and keeps one representative per cluster.
    - ``max_vif``: iteratively removes numeric columns with VIF exceeding threshold.
    """

    def __init__(
        self,
        *,
        exclude: Sequence[str] = (),
        max_missing: float = 1.0,
        max_dominant_ratio: Optional[float] = None,
        min_variance: Optional[float] = None,
        check_numeric_duplicates: bool = True,
        max_correlation: Optional[float] = None,
        correlation_method: CorrelationMethod = "spearman",
        keep_strategy: KeepStrategy = "first",
        max_vif: Optional[float] = None,
    ) -> None:
        self.exclude = exclude
        self.max_missing = max_missing
        self.max_dominant_ratio = max_dominant_ratio
        self.min_variance = min_variance
        self.check_numeric_duplicates = check_numeric_duplicates
        self.max_correlation = max_correlation
        self.correlation_method = correlation_method
        self.keep_strategy = keep_strategy
        self.max_vif = max_vif

    def _validate_params(self) -> None:
        if not isinstance(self.max_missing, Real) or not 0 <= self.max_missing <= 1:
            raise ValueError("max_missing must be between 0 and 1.")
        if isinstance(self.exclude, str):
            raise TypeError("exclude must be a collection of column names.")
        if self.max_dominant_ratio is not None:
            if (
                not isinstance(self.max_dominant_ratio, Real)
                or not 0 < self.max_dominant_ratio <= 1
            ):
                raise ValueError("max_dominant_ratio must be in (0, 1].")
        if self.min_variance is not None:
            if not isinstance(self.min_variance, Real) or self.min_variance < 0:
                raise ValueError("min_variance must be >= 0.")
        if self.max_correlation is not None:
            if (
                not isinstance(self.max_correlation, Real)
                or not 0 < self.max_correlation <= 1
            ):
                raise ValueError("max_correlation must be in (0, 1].")
        if self.correlation_method not in ("spearman", "pearson"):
            raise ValueError("correlation_method must be 'spearman' or 'pearson'.")
        if self.keep_strategy not in ("first", "min_missing", "max_variance", "target_corr"):
            raise ValueError(
                "keep_strategy must be one of 'first', 'min_missing', 'max_variance', 'target_corr'."
            )
        if self.max_vif is not None:
            if not isinstance(self.max_vif, Real) or self.max_vif <= 1.0:
                raise ValueError("max_vif must be > 1.0.")

    @staticmethod
    def _numeric_equal(col_a: pd.Series, col_b: pd.Series) -> bool:
        if not (
            pd.api.types.is_numeric_dtype(col_a)
            and pd.api.types.is_numeric_dtype(col_b)
            and not pd.api.types.is_bool_dtype(col_a)
            and not pd.api.types.is_bool_dtype(col_b)
        ):
            return False
        a = col_a.to_numpy(dtype=float)
        b = col_b.to_numpy(dtype=float)
        return bool(np.allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True))

    def _pick_cluster_winner(
        self,
        members: List[str],
        X: pd.DataFrame,
        y: Optional[pd.Series],
    ) -> str:
        if len(members) == 1 or self.keep_strategy == "first":
            return members[0]

        if self.keep_strategy == "min_missing":
            return min(members, key=lambda c: float(X[c].isna().mean()))

        if self.keep_strategy == "max_variance":
            return max(
                members,
                key=lambda c: float(pd.to_numeric(X[c], errors="coerce").var(ddof=0) or 0.0),
            )

        if self.keep_strategy == "target_corr" and y is not None:
            y_num = pd.to_numeric(pd.Series(y).reset_index(drop=True), errors="coerce")
            best_col = members[0]
            best_score = -1.0
            for c in members:
                s = pd.to_numeric(X[c].reset_index(drop=True), errors="coerce")
                corr = abs(float(s.corr(y_num, method="spearman")))
                score = corr if np.isfinite(corr) else 0.0
                if score > best_score:
                    best_score = score
                    best_col = c
            return best_col

        return members[0]

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FeatureSelector":
        """Learn column names and record one removal reason per dropped column."""
        self._validate_frame(X)
        if X.empty:
            raise ValueError("X must have at least one row and one column.")
        self._validate_params()

        excluded = set(self.exclude)
        selected: List[str] = []
        dropped: Dict[str, str] = {}
        stats_rows: Dict[str, Dict[str, float]] = {}

        # Stage 0 + Basic Stage 1 checks
        for name, column in X.items():
            missing_fraction = float(column.isna().mean())
            vc = column.value_counts(dropna=False, normalize=True)
            dom_ratio = float(vc.iloc[0]) if not vc.empty else 1.0
            n_unique = int(column.nunique(dropna=True))
            stats_rows[name] = {
                "missing_rate": missing_fraction,
                "dominant_ratio": dom_ratio,
                "n_unique": n_unique,
            }

            if name in excluded:
                dropped[name] = "excluded"
                continue
            if missing_fraction == 1.0:
                dropped[name] = "all_missing"
                continue
            if missing_fraction > self.max_missing:
                dropped[name] = "high_missing"
                continue
            if column.nunique(dropna=False) == 1:
                dropped[name] = "constant"
                continue
            if self.max_dominant_ratio is not None and dom_ratio >= self.max_dominant_ratio:
                dropped[name] = f"quasi_constant:{dom_ratio:.4f}"
                continue
            if (
                self.min_variance is not None
                and pd.api.types.is_numeric_dtype(column)
                and not pd.api.types.is_bool_dtype(column)
            ):
                var_val = float(pd.to_numeric(column, errors="coerce").var(ddof=0))
                if not np.isfinite(var_val) or var_val <= self.min_variance:
                    dropped[name] = f"low_variance:{var_val:.6g}"
                    continue

            duplicate = None
            for other in selected:
                if column.equals(X[other]) or (
                    self.check_numeric_duplicates and self._numeric_equal(column, X[other])
                ):
                    duplicate = other
                    break
            if duplicate is not None:
                dropped[name] = f"duplicate_of:{duplicate}"
            else:
                selected.append(name)

        # Stage 1b: Correlation clustering pruning
        self.correlation_clusters_: Dict[str, List[str]] = {}
        if self.max_correlation is not None:
            num_selected = [
                c
                for c in selected
                if pd.api.types.is_numeric_dtype(X[c])
                and not pd.api.types.is_bool_dtype(X[c])
            ]
            if len(num_selected) >= 2:
                corr_mat = (
                    X[num_selected]
                    .corr(method=self.correlation_method)
                    .abs()
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                np.fill_diagonal(corr_mat, 1.0)
                dist_mat = np.clip(1.0 - corr_mat, 0.0, 1.0)
                dist_mat = 0.5 * (dist_mat + dist_mat.T)

                clustering = AgglomerativeClustering(
                    metric="precomputed",
                    linkage="average",
                    distance_threshold=max(1.0 - float(self.max_correlation), 1e-12),
                    n_clusters=None,
                )
                labels = clustering.fit_predict(dist_mat)

                clusters: Dict[int, List[str]] = {}
                for col, lbl in zip(num_selected, labels):
                    clusters.setdefault(int(lbl), []).append(col)

                corr_df = pd.DataFrame(corr_mat, index=num_selected, columns=num_selected)
                to_drop = set()
                for members in clusters.values():
                    winner = self._pick_cluster_winner(members, X, y)
                    self.correlation_clusters_[winner] = list(members)
                    for col in members:
                        if col != winner:
                            pair_corr = float(corr_df.loc[col, winner])
                            dropped[col] = f"high_corr_with:{winner}({pair_corr:.3f})"
                            to_drop.add(col)

                selected = [c for c in selected if c not in to_drop]

        # Stage 1c: Iterative VIF pruning
        if self.max_vif is not None:
            num_selected = [
                c
                for c in selected
                if pd.api.types.is_numeric_dtype(X[c])
                and not pd.api.types.is_bool_dtype(X[c])
            ]
            while len(num_selected) > 1:
                vif_df = compute_vif(X[num_selected])
                top_vif = float(vif_df.iloc[0]["vif"])
                if top_vif <= self.max_vif:
                    break
                if not np.isfinite(top_vif):
                    tied = vif_df.loc[~np.isfinite(vif_df["vif"]), "feature"].tolist()
                else:
                    tied = vif_df.loc[
                        (vif_df["vif"] - top_vif).abs() <= 1e-9, "feature"
                    ].tolist()

                if len(tied) > 1 and self.keep_strategy == "target_corr" and y is not None:
                    y_num = pd.to_numeric(pd.Series(y).reset_index(drop=True), errors="coerce")
                    drop_col = min(
                        tied,
                        key=lambda c: abs(
                            float(
                                pd.to_numeric(X[c].reset_index(drop=True), errors="coerce").corr(
                                    y_num, method="spearman"
                                )
                            )
                            or 0.0
                        ),
                    )
                else:
                    # Drop later (typically derived) feature first when tied at max VIF
                    drop_col = str(tied[-1])

                vif_str = "inf" if not np.isfinite(top_vif) else f"{top_vif:.2f}"
                dropped[drop_col] = f"high_vif:{vif_str}"
                num_selected.remove(drop_col)
                selected.remove(drop_col)

        if not selected:
            raise ValueError("No features remain after filtering.")

        self.feature_names_in_ = X.columns.to_numpy(dtype=object, copy=True)
        self.n_features_in_ = X.shape[1]
        self.selected_features_: Tuple[str, ...] = tuple(selected)
        self.dropped_features_: Dict[str, str] = dropped
        self._column_stats_ = stats_rows
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the training column selection and preserve the input index."""
        check_is_fitted(self, "selected_features_")
        self._validate_frame(X)
        missing = [name for name in self.selected_features_ if name not in X.columns]
        if missing:
            raise ValueError(f"Missing selected columns: {missing}")
        return X.loc[:, list(self.selected_features_)].copy()

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return the selected names in training column order."""
        check_is_fitted(self, "selected_features_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_.")
        return np.asarray(self.selected_features_, dtype=object)

    def get_report(self) -> pd.DataFrame:
        """Return a summary audit DataFrame of kept and dropped features."""
        check_is_fitted(self, "selected_features_")
        selected_set = set(self.selected_features_)
        rows = []
        for col in self.feature_names_in_:
            st = self._column_stats_[col]
            rows.append(
                {
                    "feature": col,
                    "status": "kept" if col in selected_set else "dropped",
                    "reason": "" if col in selected_set else self.dropped_features_.get(col, ""),
                    "missing_rate": st["missing_rate"],
                    "dominant_ratio": st["dominant_ratio"],
                    "n_unique": st["n_unique"],
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _validate_frame(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not X.columns.is_unique or not all(isinstance(name, str) for name in X.columns):
            raise ValueError("X must have unique string column names.")
