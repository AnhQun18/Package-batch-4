"""Cắt outlier (clip / winsorize) theo ngưỡng học trên train."""

from __future__ import annotations

from typing import Optional

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from ._utils import ColumnsArg, logger
from .base import BaseTransformer

# Hệ số mặc định của từng phương pháp.
DEFAULT_FACTORS = {"iqr": 1.5, "zscore": 3.0, "percentile": 0.01}


class OutlierClipper(BaseTransformer):
    """Kéo giá trị nằm ngoài ngưỡng về đúng ngưỡng. Ngưỡng tính trên train, lưu lại để
    dùng cho test / dữ liệu thật.

    Tham số
    -------
    columns : Cột số cần xử lý. Bỏ trống = mọi cột "numeric" có hơn 2 giá trị khác nhau
        (không đụng cột id, cột 0/1).
    exclude : Cột không đụng tới.
    method : Cách tính ngưỡng:
        - "iqr" (mặc định): [Q1 - k*IQR, Q3 + k*IQR], hợp với đa số dữ liệu
        - "zscore": [mean - k*std, mean + k*std], hợp với dữ liệu gần phân phối chuẩn
        - "percentile": cắt k phần đuôi mỗi bên, vd k=0.01 -> [P1, P99]
    factor : Hệ số k. Bỏ trống = iqr 1.5, zscore 3, percentile 0.01.
    """

    def __init__(self, columns: ColumnsArg = None, exclude: ColumnsArg = None,
                 method: str = "iqr", factor: Optional[float] = None):
        self.columns = columns
        self.exclude = exclude
        self.method = method
        self.factor = factor

    def _fit(self, X, y):
        if self.method not in DEFAULT_FACTORS:
            raise ValueError(f"method phải là một trong {tuple(DEFAULT_FACTORS)}")
        selected = self._select(X, ("numeric",))
        if self.columns is None:
            selected = [col for col in selected if X[col].nunique() > 2]

        self.bounds_ = {}
        for col in selected:
            bounds = self._bounds(X[col])
            if bounds is not None:
                self.bounds_[col] = bounds

    def _transform(self, X):
        for col, (lower, upper) in self.bounds_.items():
            X[col] = X[col].clip(lower=lower, upper=upper)
        return X

    def _bounds(self, series: pd.Series) -> Optional[tuple[float, float]]:
        if not is_numeric_dtype(series) or is_bool_dtype(series):
            raise TypeError(f"OutlierClipper chỉ xử lý được cột số; cột {series.name!r} có kiểu {series.dtype}.")
        k = DEFAULT_FACTORS[self.method] if self.factor is None else self.factor
        values = series.dropna()

        if self.method == "percentile":
            return float(values.quantile(k)), float(values.quantile(1 - k))
        if self.method == "iqr":
            q1, q3 = values.quantile([0.25, 0.75])
            low, high, spread = q1, q3, q3 - q1
        else:
            low = high = values.mean()
            spread = values.std()

        if not spread or pd.isna(spread):
            logger.warning("OutlierClipper: cột %r không có độ phân tán, bỏ qua.", series.name)
            return None
        return float(low - k * spread), float(high + k * spread)
