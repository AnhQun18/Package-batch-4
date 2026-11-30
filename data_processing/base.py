"""Lớp nền cho mọi transformer: luôn trả về DataFrame, kiểm tra schema, chọn cột theo loại."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ._utils import as_list, resolve_columns

# Nhóm kiểu dùng để so schema lúc fit và lúc transform (int và float coi như cùng "numeric").
DTYPE_GROUPS = ("numeric", "boolean", "datetime", "text")
# Các cặp nhóm kiểu được coi là tương thích (vd cột cờ 0/1 lúc train, True/False lúc chạy thật).
COMPATIBLE_GROUPS = {frozenset({"numeric", "boolean"})}


class SchemaError(ValueError):
    """Dữ liệu đưa vào transform() khác cấu trúc so với lúc fit(): thiếu cột hoặc sai kiểu."""


class SchemaWarning(UserWarning):
    """Dữ liệu đưa vào transform() có cột thừa so với lúc fit (cột thừa bị bỏ qua).

    Muốn coi đây là lỗi (vd khi chạy production):
        warnings.simplefilter("error", dp.SchemaWarning)
    """


class BaseTransformer(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    """Lớp nền: lớp con chỉ cần viết `_fit(X, y)` và `_transform(X)`.

    Lớp nền lo phần chung:
    - nhận và trả về pandas DataFrame (không bao giờ trả NumPy array);
    - lưu schema (tên cột + nhóm kiểu) lúc fit, kiểm tra lại lúc transform;
    - cột thừa lúc transform bị bỏ qua (cảnh báo SchemaWarning), thứ tự cột luôn giống lúc fit;
    - dùng được trong sklearn Pipeline, kể cả khi gọi Pipeline.set_output(...).
    """

    def fit(self, X: pd.DataFrame, y=None) -> "BaseTransformer":
        X = _as_frame(X)
        self._record_schema(X)
        self._fit(X, y)
        self.feature_names_out_ = list(self._transform(X.head(1).copy()).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "input_schema_")
        X = align_to_schema(_as_frame(X), self.input_schema_, type(self).__name__)
        return self._transform(X.copy())

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def set_output(self, *, transform: Optional[str] = None) -> "BaseTransformer":
        """Luôn trả về DataFrame; hàm này có để tương thích với sklearn Pipeline.set_output."""
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)

    # ------------------------------------------------------------- cho lớp con

    def _fit(self, X: pd.DataFrame, y) -> None:
        """Học trạng thái từ X (mặc định: không cần học gì)."""

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def _select(self, X: pd.DataFrame, default_types: tuple[str, ...]) -> list[str]:
        """Cột bước này xử lý: `self.columns` nếu có, không thì theo loại; luôn bỏ `self.exclude`."""
        wanted = self.columns if self.columns is not None else list(default_types)
        excluded = set(as_list(self.exclude))
        return [col for col in resolve_columns(X, wanted) if col not in excluded]

    def _record_schema(self, X: pd.DataFrame) -> None:
        self.input_schema_ = {col: dtype_group(X[col]) for col in X.columns}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]


def dtype_group(series: pd.Series) -> str:
    """Nhóm kiểu của một cột: numeric, boolean, datetime hoặc text."""
    if is_bool_dtype(series):
        return "boolean"
    if is_datetime64_any_dtype(series):
        return "datetime"
    if is_numeric_dtype(series):
        return "numeric"
    return "text"


def align_to_schema(X: pd.DataFrame, schema: dict[str, str], step: str) -> pd.DataFrame:
    """Kiểm tra X có đủ cột và đúng kiểu như lúc fit; trả về X với đúng thứ tự cột lúc fit."""
    missing = [col for col in schema if col not in X.columns]
    if missing:
        raise SchemaError(f"{step}: dữ liệu thiếu cột so với lúc fit: {missing}")

    bool_objects = {
        col for col, expected in schema.items()
        if expected in ("boolean", "numeric") and _is_bool_object(X[col])
    }
    wrong = []
    for col, expected in schema.items():
        actual = "boolean" if col in bool_objects else dtype_group(X[col])
        compatible = actual == expected or frozenset({actual, expected}) in COMPATIBLE_GROUPS
        if not compatible and X[col].notna().any():  # cột toàn rỗng thì không xét kiểu
            wrong.append(f"'{col}' lúc fit là {expected}, giờ là {actual}")
    if wrong:
        raise SchemaError(f"{step}: sai kiểu dữ liệu so với lúc fit: " + "; ".join(wrong))

    extra = [col for col in X.columns if col not in schema]
    if extra:
        warnings.warn(f"{step}: bỏ qua các cột không có lúc fit: {extra}", SchemaWarning, stacklevel=3)

    aligned = X[list(schema)].copy()
    for col, expected in schema.items():
        if col in bool_objects:
            aligned[col] = pd.array(aligned[col], dtype="boolean")
        # Cột toàn rỗng (vd batch 1 dòng có None) bị pandas đọc thành object: đưa về đúng kiểu lúc fit.
        elif aligned[col].isna().all() and dtype_group(aligned[col]) != expected:
            aligned[col] = _empty_like(expected, aligned.index)
    return aligned


def _is_bool_object(series: pd.Series) -> bool:
    """Cột object chỉ chứa True/False xen None (vd batch mới có ô thiếu ở cột bool)."""
    if dtype_group(series) != "text":
        return False
    values = series.dropna()
    return not values.empty and all(isinstance(v, (bool, np.bool_)) for v in values)


def _empty_like(group: str, index: pd.Index) -> pd.Series:
    dtype = {"numeric": "float64", "boolean": "boolean", "datetime": "datetime64[ns]"}.get(group, object)
    return pd.Series(pd.NA if group == "boolean" else None, index=index, dtype=dtype)


def _as_frame(X) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Cần pandas DataFrame, nhận được {type(X).__name__}.")
    return X
