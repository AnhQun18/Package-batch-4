"""Điền giá trị thiếu (missing values)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ._utils import ColumnsArg, logger
from .base import BaseTransformer
from .column_types import column_types

NUMERIC_STRATEGIES = ("median", "mean", "zero")
CATEGORICAL_STRATEGIES = ("constant", "most_frequent")
INDICATOR_SUFFIX = "_was_missing"


class MissingImputer(BaseTransformer):
    """Điền ô thiếu. Giá trị điền được học trên train và dùng lại y nguyên lúc transform.

    Học giá trị điền cho TẤT CẢ các cột được chọn, kể cả cột không thiếu ô nào trong
    train, nên khi dữ liệu thật bất ngờ có ô thiếu ở cột đó thì vẫn được điền.

    Tham số
    -------
    columns : Cột / loại cột cần điền. Bỏ trống = mọi cột "numeric", "categorical", "boolean"
        (không đụng cột id, văn bản tự do và ngày giờ).
    exclude : Cột không đụng tới.
    numeric : Cách điền cột số: "median" (mặc định), "mean", "zero".
    categorical : Cách điền cột category / boolean: "constant" (điền `fill_value`, mặc định)
        hoặc "most_frequent" (giá trị xuất hiện nhiều nhất).
    fill_value : Giá trị điền khi categorical="constant".
    add_indicator : True để thêm cột cờ <tên>_was_missing (0/1) cho các cột có ô thiếu trong train.
    """

    def __init__(self, columns: ColumnsArg = None, exclude: ColumnsArg = None, numeric: str = "median",
                 categorical: str = "constant", fill_value: Any = "UNKNOWN", add_indicator: bool = False):
        self.columns = columns
        self.exclude = exclude
        self.numeric = numeric
        self.categorical = categorical
        self.fill_value = fill_value
        self.add_indicator = add_indicator

    def _fit(self, X, y):
        _check_choice("numeric", self.numeric, NUMERIC_STRATEGIES)
        _check_choice("categorical", self.categorical, CATEGORICAL_STRATEGIES)
        selected = self._select(X, ("numeric", "categorical", "boolean"))
        types = column_types(X[selected])
        numeric_columns = set(types["numeric"])

        self.fill_values_ = {
            col: self._numeric_value(X[col]) if col in numeric_columns else self._other_value(X[col])
            for col in selected
        }
        self.indicator_columns_ = (
            [col for col in selected if X[col].isna().any()] if self.add_indicator else []
        )

    def _transform(self, X):
        for col in self.indicator_columns_:
            X[f"{col}{INDICATOR_SUFFIX}"] = X[col].isna().astype("int8")
        for col, value in self.fill_values_.items():
            X[col] = _fillna(X[col], value)
        return X

    def _numeric_value(self, series: pd.Series) -> Any:
        value = {"median": series.median, "mean": series.mean, "zero": lambda: 0}[self.numeric]()
        if pd.isna(value):
            logger.warning("MissingImputer: cột %r rỗng hoàn toàn trong train, điền 0.", series.name)
            return 0
        return value

    def _other_value(self, series: pd.Series) -> Any:
        if self.categorical == "constant":
            return self.fill_value
        modes = series.mode(dropna=True)
        if modes.empty:
            logger.warning("MissingImputer: cột %r rỗng hoàn toàn trong train, điền %r.",
                           series.name, self.fill_value)
            return self.fill_value
        return modes.iloc[0]


def _fillna(series: pd.Series, value: Any) -> pd.Series:
    if isinstance(series.dtype, pd.CategoricalDtype) and value not in series.cat.categories:
        series = series.cat.add_categories([value])
    if series.dtype == object:
        return series.where(series.notna(), value)  # tránh pandas tự đổi kiểu cột chữ
    return series.fillna(value)


def _check_choice(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} phải là một trong {allowed}, nhận được {value!r}")
