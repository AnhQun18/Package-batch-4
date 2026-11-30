"""Làm sạch cơ bản: tên cột, chữ, ép kiểu (schema casting), gộp biến thể category."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ._utils import TEXT_DTYPES, ColumnsArg, as_list, resolve_columns
from .base import BaseTransformer
from .detect import detect_date_columns, detect_numeric_columns
from .schema import standardize_column_names, to_numeric
from .text import normalize_categories

# Các chuỗi thường dùng thay cho "không có dữ liệu" (so khớp không phân biệt hoa thường).
DEFAULT_MISSING_TOKENS = (
    "", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "#n/a", "missing",
)
VIETNAMESE_NUMBER_FORMAT = {"thousands_sep": ".", "decimal_sep": ","}


class ColumnNameCleaner(BaseTransformer):
    """Đổi tên cột về snake_case, bỏ dấu: "Giá ($)" -> "gia", "totalPrice" -> "total_price".

    Tham số
    -------
    remove_accents : True để bỏ dấu tiếng Việt trong tên cột.
    """

    def __init__(self, remove_accents: bool = True):
        self.remove_accents = remove_accents

    def _fit(self, X, y):
        renamed = standardize_column_names(X, self.remove_accents)
        self.mapping_ = dict(zip(X.columns, renamed.columns))

    def _transform(self, X):
        return X.rename(columns=self.mapping_)


class TextCleaner(BaseTransformer):
    """Làm sạch ô chữ: bỏ khoảng trắng thừa, chuẩn hóa Unicode tiếng Việt (NFC),
    đổi "N/A", "null", "-", "" ... thành NaN. Ô không phải chữ được giữ nguyên.

    Tham số
    -------
    columns : Cột cần làm sạch. Bỏ trống = mọi cột kiểu chữ.
    exclude : Cột không đụng tới.
    missing_tokens : Các chuỗi được coi là thiếu dữ liệu.
    """

    def __init__(self, columns: ColumnsArg = None, exclude: ColumnsArg = None,
                 missing_tokens: Sequence[str] = DEFAULT_MISSING_TOKENS):
        self.columns = columns
        self.exclude = exclude
        self.missing_tokens = missing_tokens

    def _fit(self, X, y):
        chosen = resolve_columns(X, self.columns, dtype_include=TEXT_DTYPES)
        self.columns_ = [col for col in chosen if col not in set(as_list(self.exclude))]

    def _transform(self, X):
        tokens = {str(token).strip().lower() for token in self.missing_tokens}
        for col in self.columns_:
            X[col] = _clean_strings(X[col], tokens)
        return X


class TypeCaster(BaseTransformer):
    """Ép kiểu: chuyển cột chữ thực chất là số / ngày giờ sang đúng kiểu.

    Cột nào là số / ngày được quyết định lúc fit (trên train) và giữ nguyên lúc transform.
    Số: đọc được "1,200", "$5", "(50)" -> -50, "15%". Ngày: nhiều định dạng lẫn lộn.
    Giá trị không đọc được thành NaN / NaT.

    Tham số
    -------
    numeric : "auto" (tự tìm), danh sách cột, hoặc None (không chuyển cột nào sang số).
    dates : "auto" (tự tìm), danh sách cột, hoặc None.
    exclude : Cột không đụng tới khi tự tìm.
    vietnamese_numbers : True nếu số viết kiểu "1.234,5" (dấu chấm hàng nghìn, phẩy thập phân).
    dayfirst : True nếu ngày viết ngày/tháng/năm (mặc định); False cho kiểu Mỹ tháng/ngày/năm.
    """

    def __init__(self, numeric: Union[str, ColumnsArg] = "auto", dates: Union[str, ColumnsArg] = "auto",
                 exclude: ColumnsArg = None, vietnamese_numbers: bool = False, dayfirst: bool = True):
        self.numeric = numeric
        self.dates = dates
        self.exclude = exclude
        self.vietnamese_numbers = vietnamese_numbers
        self.dayfirst = dayfirst

    def _fit(self, X, y):
        candidates = X.drop(columns=[c for c in as_list(self.exclude) if c in X.columns])
        self.numeric_columns_ = self._choose(self.numeric, candidates,
                                             lambda df: detect_numeric_columns(df, **self._number_format()))
        remaining = candidates.drop(columns=self.numeric_columns_)
        self.date_columns_ = self._choose(self.dates, remaining,
                                          lambda df: detect_date_columns(df, dayfirst=self.dayfirst))

    def _transform(self, X):
        if self.numeric_columns_:
            X = to_numeric(X, self.numeric_columns_, **self._number_format())
        for col in self.date_columns_:
            X[col] = pd.to_datetime(X[col], format="mixed", dayfirst=self.dayfirst, errors="coerce")
        return X

    def _number_format(self) -> dict:
        return dict(VIETNAMESE_NUMBER_FORMAT) if self.vietnamese_numbers else {}

    @staticmethod
    def _choose(setting, df: pd.DataFrame, detect) -> list[str]:
        if setting is None:
            return []
        if setting == "auto":
            return detect(df)
        return resolve_columns(df, setting)


class CategoryMerger(BaseTransformer):
    """Gộp các cách viết khác nhau về một tên chuẩn, không phân biệt hoa thường, dấu,
    khoảng trắng: "ha noi", " HÀ NỘI " đều khớp "Hà Nội".

    Tham số
    -------
    mapping : {tên_cột: {tên_chuẩn: [các biến thể]}},
        vd {"thanh_pho": {"Hà Nội": ["HN"], "TP.HCM": ["HCM", "Sài Gòn"]}}.
    others : Giá trị thay cho những gì không khớp mapping, vd "Khác". Bỏ trống = giữ nguyên.
    """

    def __init__(self, mapping: Optional[dict[str, dict[str, list[str]]]] = None, others: Any = None):
        self.mapping = mapping
        self.others = others

    def _fit(self, X, y):
        resolve_columns(X, list(self.mapping or {}))  # báo lỗi sớm nếu sai tên cột

    def _transform(self, X):
        unmatched = "keep" if self.others is None else "replace"
        for col, variants in (self.mapping or {}).items():
            X = normalize_categories(X, col, variants, unmatched=unmatched, replacement=self.others)
        return X


def _clean_strings(series: pd.Series, missing_tokens: set[str]) -> pd.Series:
    """Làm sạch các ô chuỗi; mỗi chuỗi khác nhau chỉ xử lý một lần nên chạy nhanh."""
    is_string = series.map(type).eq(str).to_numpy()
    if not is_string.any():
        return series
    strings = series[is_string]
    distinct = pd.Series(pd.unique(strings), dtype=object)
    cleaned = distinct.str.normalize("NFC").str.split().str.join(" ")
    lookup = {
        raw: (np.nan if new.lower() in missing_tokens else new)
        for raw, new in zip(distinct, cleaned)
    }
    result = series.astype(object).copy()
    result[is_string] = strings.map(lookup).to_numpy()
    return result
