"""Mã hóa biến category: one-hot, ordinal, frequency, target. Xử lý được giá trị lạ lúc chạy thật."""

from __future__ import annotations

from typing import Optional, Union

import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

from ._utils import ColumnsArg
from .base import BaseTransformer, align_to_schema, _as_frame

METHODS = ("onehot", "ordinal", "frequency", "target")
# Ô thiếu được coi là một category riêng khi mã hóa.
MISSING_CATEGORY = "__MISSING__"
# Giá trị gán cho category chưa từng thấy lúc train (ordinal / frequency).
UNKNOWN_CODE = -1


class CategoryEncoder(BaseTransformer):
    """Mã hóa các cột category thành số.

    Category chưa từng thấy lúc train KHÔNG làm crash pipeline:
    - onehot: mọi cột one-hot của biến đó bằng 0 (hoặc vào nhóm "infrequent" nếu có
      đặt min_frequency / max_categories)
    - ordinal: -1
    - frequency: 0
    - target: giá trị trung bình của target trên train

    Tham số
    -------
    columns : Cột / loại cột cần mã hóa. Bỏ trống = mọi cột "categorical".
    exclude : Cột không đụng tới.
    method : "onehot" (mặc định), "ordinal", "frequency" (tỉ lệ xuất hiện trong train)
        hoặc "target" (trung bình target, cần truyền y khi fit; tự chia fold để tránh rò rỉ).
    min_frequency : (onehot) Category xuất hiện ít hơn số lần (hoặc tỉ lệ) này được gộp thành
        một cột "infrequent".
    max_categories : (onehot) Số cột one-hot tối đa cho mỗi biến; phần còn lại gộp vào "infrequent".
    """

    def __init__(self, columns: ColumnsArg = None, exclude: ColumnsArg = None, method: str = "onehot",
                 min_frequency: Optional[Union[int, float]] = None, max_categories: Optional[int] = None):
        self.columns = columns
        self.exclude = exclude
        self.method = method
        self.min_frequency = min_frequency
        self.max_categories = max_categories

    def fit_transform(self, X, y=None, **fit_params):
        if self.method != "target":
            return super().fit_transform(X, y)
        # Target encoding: fit_transform dùng cross-fitting của sklearn để tránh rò rỉ target.
        self.fit(X, y)
        X = align_to_schema(_as_frame(X), self.input_schema_, type(self).__name__)
        if not self.columns_:
            return X.copy()
        encoded = self.encoder_.fit_transform(_as_categories(X[self.columns_]), y)
        return self._combine(X.copy(), encoded)

    def _fit(self, X, y):
        if self.method not in METHODS:
            raise ValueError(f"method phải là một trong {METHODS}")
        self.columns_ = self._select(X, ("categorical",))
        self.encoder_ = None
        if not self.columns_:
            return
        data = _as_categories(X[self.columns_])
        if self.method == "frequency":
            self.encoder_ = {col: data[col].value_counts(normalize=True).to_dict() for col in self.columns_}
            return
        if self.method == "target" and y is None:
            raise ValueError('method="target" cần truyền y khi fit.')
        self.encoder_ = self._build_sklearn_encoder().fit(data, y)

    def _transform(self, X):
        if not self.columns_:
            return X
        data = _as_categories(X[self.columns_])
        if self.method == "frequency":
            encoded = pd.DataFrame(
                {col: data[col].map(self.encoder_[col]).fillna(0.0) for col in self.columns_},
                index=X.index,
            )
        else:
            encoded = self.encoder_.transform(data)
        return self._combine(X, encoded)

    def _build_sklearn_encoder(self):
        if self.method == "onehot":
            grouping = self.min_frequency is not None or self.max_categories is not None
            encoder = OneHotEncoder(
                handle_unknown="infrequent_if_exist" if grouping else "ignore",
                min_frequency=self.min_frequency,
                max_categories=self.max_categories,
                sparse_output=False,
            )
        elif self.method == "ordinal":
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=UNKNOWN_CODE)
        else:
            encoder = TargetEncoder(random_state=0)
        return encoder.set_output(transform="pandas")

    def _combine(self, X: pd.DataFrame, encoded: pd.DataFrame) -> pd.DataFrame:
        encoded.index = X.index
        return pd.concat([X.drop(columns=self.columns_), encoded], axis=1)


def _as_categories(data: pd.DataFrame) -> pd.DataFrame:
    """Đưa về chuỗi đồng nhất; ô thiếu thành một category riêng."""
    return data.astype(object).where(data.notna(), MISSING_CATEGORY).astype(str)
