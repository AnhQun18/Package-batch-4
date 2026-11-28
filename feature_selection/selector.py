"""Target-independent feature filtering for pandas DataFrames."""

from numbers import Real

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FeatureSelector(TransformerMixin, BaseEstimator):
    """Learn which columns to keep using training data alone.

    exclude lists columns unavailable at prediction time or excluded by domain
    policy. max_missing controls the largest allowed missing fraction and
    defaults to 1.0. All-missing and constant columns are removed regardless.
    Of identically valued columns with the same dtype, keep the first.
    """

    def __init__(self, *, exclude=(), max_missing=1.0):
        self.exclude = exclude
        self.max_missing = max_missing

    def fit(self, X, y=None):
        """Learn column names and record one removal reason per dropped column."""
        self._validate_frame(X)
        if X.empty:
            raise ValueError("X must have at least one row and one column.")
        if not isinstance(self.max_missing, Real) or not 0 <= self.max_missing <= 1:
            raise ValueError("max_missing must be between 0 and 1.")
        if isinstance(self.exclude, str):
            raise TypeError("exclude must be a collection of column names.")
        excluded = set(self.exclude)
        selected = []
        dropped = {}

        for name, column in X.items():
            if name in excluded:
                dropped[name] = "excluded"
                continue
            missing_fraction = column.isna().mean()
            if missing_fraction == 1:
                dropped[name] = "all_missing"
            elif missing_fraction > self.max_missing:
                dropped[name] = "high_missing"
            elif column.nunique(dropna=False) == 1:
                dropped[name] = "constant"
            else:
                duplicate = next(
                    (other for other in selected if column.equals(X[other])),
                    None,
                )
                if duplicate is None:
                    selected.append(name)
                else:
                    dropped[name] = f"duplicate_of:{duplicate}"

        if not selected:
            raise ValueError("No features remain after filtering.")

        self.feature_names_in_ = X.columns.to_numpy(dtype=object, copy=True)
        self.n_features_in_ = X.shape[1]
        self.selected_features_ = tuple(selected)
        self.dropped_features_ = dropped
        return self

    def transform(self, X):
        """Apply the training column selection and preserve the input index."""
        check_is_fitted(self, "selected_features_")
        self._validate_frame(X)
        missing = [name for name in self.selected_features_ if name not in X.columns]
        if missing:
            raise ValueError(f"Missing selected columns: {missing}")
        return X.loc[:, list(self.selected_features_)].copy()

    def get_feature_names_out(self, input_features=None):
        """Return the selected names in training column order."""
        check_is_fitted(self, "selected_features_")
        if input_features is not None and not np.array_equal(
            input_features, self.feature_names_in_
        ):
            raise ValueError("input_features must match feature_names_in_.")
        return np.asarray(self.selected_features_, dtype=object)

    @staticmethod
    def _validate_frame(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not X.columns.is_unique or not all(isinstance(name, str) for name in X.columns):
            raise ValueError("X must have unique string column names.")
