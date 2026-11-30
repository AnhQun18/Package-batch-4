"""Mã hóa biến category: one-hot, ordinal, frequency, target. Xử lý được giá trị lạ lúc chạy thật."""

from __future__ import annotations

import warnings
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
# Cột có ít giá trị khác nhau hơn mức này luôn được one-hot, dù bảng nhỏ.
HIGH_CARDINALITY_MIN_UNIQUE = 10


class CategoryEncoder(BaseTransformer):
    """Mã hóa các cột category thành số.

    Category chưa từng thấy lúc train KHÔNG làm crash pipeline:
    - onehot: mọi cột one-hot của biến đó bằng 0 (hoặc vào nhóm "infrequent" nếu có
      đặt min_frequency / max_categories)
    - ordinal: -1
    - frequency: 0
    - target: giá trị trung bình của target trên train

    Với onehot, cột có QUÁ NHIỀU giá trị khác nhau (sẽ sinh quá nhiều cột) được tự chuyển
    sang frequency encoding, kèm cảnh báo. Xem `max_unique_ratio`.

    Tham số
    -------
    columns : Cột / loại cột cần mã hóa. Bỏ trống = mọi cột "categorical".
    exclude : Cột không đụng tới.
    method : "onehot" (mặc định), "ordinal", "frequency" (tỉ lệ xuất hiện trong train)
        hoặc "target" (trung bình target, cần truyền y khi fit; tự chia fold để tránh rò rỉ).
    min_frequency : (onehot) Category xuất hiện ít hơn số lần (hoặc tỉ lệ) này được gộp thành
        một cột "infrequent".
    max_categories : (onehot) Số cột one-hot tối đa cho mỗi biến; phần còn lại gộp vào "infrequent".
    max_unique_ratio : (onehot) Cột có hơn 10 giá trị khác nhau VÀ số giá trị khác nhau vượt
        tỉ lệ này nhân số dòng (mặc định 0.5 = một nửa) thì dùng frequency thay vì one-hot.
        Đặt None để luôn one-hot.
    """

    def __init__(self, columns: ColumnsArg = None, exclude: ColumnsArg = None, method: str = "onehot",
                 min_frequency: Optional[Union[int, float]] = None, max_categories: Optional[int] = None,
                 max_unique_ratio: Optional[float] = 0.5):
        self.columns = columns
        self.exclude = exclude
        self.method = method
        self.min_frequency = min_frequency
        self.max_categories = max_categories
        self.max_unique_ratio = max_unique_ratio

    def fit_transform(self, X, y=None, **fit_params):
        if self.method != "target":
            return super().fit_transform(X, y)
        # Target encoding: fit_transform dùng cross-fitting của sklearn để tránh rò rỉ target.
        self.fit(X, y)
        X = align_to_schema(_as_frame(X), self.input_schema_, type(self).__name__)
        return self._encode(X.copy(), cross_fit_y=y)

    def _fit(self, X, y):
        if self.method not in METHODS:
            raise ValueError(f"method phải là một trong {METHODS}")
        self.columns_ = self._select(X, ("categorical",))
        data = _as_categories(X[self.columns_])

        if self.method == "frequency":
            self.frequency_columns_ = list(self.columns_)
        elif self.method == "onehot":
            self.frequency_columns_ = self._too_many_categories(data)
        else:
            self.frequency_columns_ = []
        self.sklearn_columns_ = [col for col in self.columns_ if col not in self.frequency_columns_]

        self.frequency_maps_ = {
            col: data[col].value_counts(normalize=True).to_dict() for col in self.frequency_columns_
        }
        self.encoder_ = None
        if self.sklearn_columns_:
            if self.method == "target" and y is None:
                raise ValueError('method="target" cần truyền y khi fit.')
            self.encoder_ = self._build_sklearn_encoder().fit(data[self.sklearn_columns_], y)

    def _transform(self, X):
        return self._encode(X)

    def _encode(self, X: pd.DataFrame, cross_fit_y=None) -> pd.DataFrame:
        if not self.columns_:
            return X
        data = _as_categories(X[self.columns_])
        parts = []
        if self.encoder_ is not None:
            sklearn_data = data[self.sklearn_columns_]
            if cross_fit_y is not None:
                parts.append(self.encoder_.fit_transform(sklearn_data, cross_fit_y))
            else:
                parts.append(self.encoder_.transform(sklearn_data))
        if self.frequency_columns_:
            parts.append(pd.DataFrame(
                {col: data[col].map(self.frequency_maps_[col]).fillna(0.0) for col in self.frequency_columns_},
                index=X.index,
            ))
        for part in parts:
            part.index = X.index
        return pd.concat([X.drop(columns=self.columns_), *parts], axis=1)

    def _too_many_categories(self, data: pd.DataFrame) -> list[str]:
        if self.max_unique_ratio is None:
            return []
        limit = self.max_unique_ratio * len(data)
        found = [
            col for col in data.columns
            if data[col].nunique() > max(HIGH_CARDINALITY_MIN_UNIQUE, limit)
        ]
        if found:
            warnings.warn(
                f"CategoryEncoder: {found} có quá nhiều giá trị khác nhau để one-hot, "
                f"đã dùng frequency encoding. Đặt max_unique_ratio=None để vẫn one-hot.",
                UserWarning, stacklevel=4,
            )
        return found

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


def _as_categories(data: pd.DataFrame) -> pd.DataFrame:
    """Đưa về chuỗi đồng nhất; ô thiếu thành một category riêng."""
    return data.astype(object).where(data.notna(), MISSING_CATEGORY).astype(str)
