"""Scale / biến đổi phân phối cho cột số."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import MinMaxScaler, PowerTransformer, RobustScaler, StandardScaler

from ._utils import ColumnsArg
from .base import BaseTransformer

SKLEARN_SCALERS = {
    "standard": StandardScaler,
    "robust": RobustScaler,
    "minmax": MinMaxScaler,
    "yeo-johnson": lambda: PowerTransformer(method="yeo-johnson"),
}
METHODS = (*SKLEARN_SCALERS, "log1p")


class NumericScaler(BaseTransformer):
    """Scale hoặc biến đổi phân phối các cột số. Tham số học trên train, dùng lại cho test.

    Tham số
    -------
    columns : Cột / loại cột cần scale. Bỏ trống = mọi cột "numeric"
        (không đụng cột id, cột 0/1, cột one-hot).
    exclude : Cột không đụng tới.
    method :
        - "standard" (mặc định): trung bình 0, độ lệch chuẩn 1
        - "robust": dùng trung vị và IQR, ít bị outlier ảnh hưởng
        - "minmax": đưa về [0, 1]
        - "yeo-johnson": làm phân phối gần chuẩn hơn (dữ liệu lệch), chấp nhận số âm
        - "log1p": log(1 + x) cho dữ liệu lệch phải không âm (giá, số lượng);
          giá trị âm lúc transform được cắt về 0
    """

    def __init__(self, columns: ColumnsArg = None, exclude: ColumnsArg = None, method: str = "standard"):
        self.columns = columns
        self.exclude = exclude
        self.method = method

    def _fit(self, X, y):
        if self.method not in METHODS:
            raise ValueError(f"method phải là một trong {METHODS}")
        self.columns_ = self._select(X, ("numeric",))
        self.scaler_ = None
        if not self.columns_:
            return
        if self.method == "log1p":
            negative = [col for col in self.columns_ if (X[col] < 0).any()]
            if negative:
                raise ValueError(f'method="log1p" cần dữ liệu không âm; các cột có số âm: {negative}')
            return
        self.scaler_ = SKLEARN_SCALERS[self.method]().set_output(transform="pandas").fit(X[self.columns_])

    def _transform(self, X):
        if not self.columns_:
            return X
        if self.method == "log1p":
            X[self.columns_] = np.log1p(X[self.columns_].clip(lower=0))
        else:
            X[self.columns_] = self.scaler_.transform(X[self.columns_])
        return X
