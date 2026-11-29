"""Phân loại cột: numeric, categorical, temporal, boolean, id, text.

Dùng để chọn cột theo loại thay vì liệt kê tên, vd Cleaner().fill_missing("numeric").
"""

from __future__ import annotations

import re
from typing import Optional

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)

from ._utils import as_list, resolve_columns

TYPE_NAMES = ("numeric", "categorical", "temporal", "boolean", "id", "text")

# Một cột chỉ được coi là ID khi có đủ dữ liệu để chắc chắn (tránh nhầm với bảng nhỏ).
ID_MIN_ROWS = 20
ID_MIN_UNIQUE_RATIO = 0.95
# Tên cột số gợi ý đó là mã định danh: id, ma, code, key, uuid (đứng riêng hoặc nối bằng _).
ID_NAME_PATTERN = re.compile(r"(^|_)(id|ma|code|key|uuid)($|_)")
# Cột chữ được coi là văn bản tự do (ghi chú, mô tả) khi dài và ít lặp lại.
TEXT_MIN_AVG_LENGTH = 30
TEXT_MIN_UNIQUE_RATIO = 0.5

Overrides = dict[str, list[str]]


def column_types(df: pd.DataFrame, overrides: Optional[dict] = None) -> dict[str, list[str]]:
    """Phân loại mọi cột của df.

    Kết quả dạng {"numeric": [...], "categorical": [...], "temporal": [...],
    "boolean": [...], "id": [...], "text": [...]}.

    Tham số
    -------
    df : DataFrame cần phân loại (nên chuyển kiểu trước, vd bằng auto_clean).
    overrides : Sửa phân loại cho một số cột, vd {"id": ["ma_kh"], "categorical": "rating"}.
    """
    forced = _normalize_overrides(overrides)
    result: dict[str, list[str]] = {name: [] for name in TYPE_NAMES}
    for col in df.columns:
        result[forced.get(col) or infer_column_type(df[col])].append(col)
    return result


def infer_column_type(series: pd.Series) -> str:
    """Đoán loại của một cột (một trong TYPE_NAMES)."""
    if is_bool_dtype(series):
        return "boolean"
    if is_datetime64_any_dtype(series):
        return "temporal"

    values = series.dropna()
    looks_unique = len(values) >= ID_MIN_ROWS and values.nunique() / len(values) >= ID_MIN_UNIQUE_RATIO

    if is_numeric_dtype(series):
        if len(values) and values.isin([0, 1]).all():
            return "boolean"  # cột cờ 0/1
        named_like_id = bool(ID_NAME_PATTERN.search(str(series.name).lower()))
        return "id" if looks_unique and is_integer_dtype(series) and named_like_id else "numeric"

    if looks_unique:
        return "text" if _average_length(values) >= TEXT_MIN_AVG_LENGTH else "id"
    if len(values) and values.nunique() / len(values) >= TEXT_MIN_UNIQUE_RATIO \
            and _average_length(values) >= TEXT_MIN_AVG_LENGTH:
        return "text"
    return "categorical"


def select_columns(
    df: pd.DataFrame,
    columns,
    default_types: tuple[str, ...],
    overrides: Optional[dict] = None,
) -> list[str]:
    """Đổi tham số `columns` thành danh sách tên cột.

    `columns` có thể là: None (= các loại trong default_types), tên cột, tên loại
    ("numeric", "categorical", ...), hoặc danh sách trộn cả hai.
    Tên cột thật được ưu tiên hơn tên loại nếu trùng nhau.
    """
    wanted = list(default_types) if columns is None else as_list(columns)
    types = None
    selected: list[str] = []
    for item in wanted:
        if item in df.columns:
            names = [item]
        elif item in TYPE_NAMES:
            types = types or column_types(df, overrides)
            names = types[item]
        else:
            resolve_columns(df, item)  # báo lỗi rõ ràng: không có cột này
            names = []
        selected.extend(name for name in names if name not in selected)
    return selected


def _normalize_overrides(overrides: Optional[dict]) -> dict[str, str]:
    forced: dict[str, str] = {}
    for type_name, cols in (overrides or {}).items():
        if type_name not in TYPE_NAMES:
            raise ValueError(f"Loại cột không hợp lệ {type_name!r}; chọn trong {TYPE_NAMES}")
        for col in as_list(cols):
            forced[col] = type_name
    return forced


def _average_length(values: pd.Series) -> float:
    return float(values.astype(str).str.len().mean())
