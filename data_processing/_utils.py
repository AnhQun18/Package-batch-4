"""Hàm tiện ích dùng chung nội bộ cho package data_processing.

Không gọi trực tiếp các hàm ở đây từ notebook; chúng chỉ phục vụ các module khác.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from typing import Optional, Sequence, Union

import pandas as pd

logger = logging.getLogger("data_processing")

# Kiểu chung cho tham số `columns`: tên cột, tên loại cột, danh sách, hoặc None (= tự chọn).
ColumnsArg = Optional[Union[str, Sequence[str]]]

TEXT_DTYPES = ["object", "string"]

# Tên loại cột dùng được trong mọi tham số `columns`, xem column_types.py.
TYPE_NAMES = ("numeric", "categorical", "temporal", "boolean", "id", "text")


def resolve_columns(
    df: pd.DataFrame,
    columns: ColumnsArg = None,
    dtype_include: Optional[Sequence[str]] = None,
) -> list[str]:
    """Chuẩn hóa tham số `columns` thành list tên cột và kiểm tra cột có tồn tại.

    Tham số
    -------
    df : DataFrame cần lấy cột.
    columns : Một hoặc danh sách gồm tên cột và/hoặc tên loại cột
        ("numeric", "categorical", "temporal", "boolean", "id", "text").
        Tên cột thật được ưu tiên nếu trùng với tên loại.
        Nếu None thì lấy tất cả cột (hoặc chỉ các cột có kiểu nằm trong `dtype_include`).
    dtype_include : Danh sách kiểu dữ liệu dùng để tự chọn cột khi `columns` là None,
        ví dụ ["number"] hoặc ["object", "string"].
    """
    if columns is None:
        if dtype_include is None:
            return list(df.columns)
        return list(df.select_dtypes(include=list(dtype_include)).columns)

    selected: list = []
    missing = []
    types = None
    for item in as_list(columns):
        if item in df.columns:
            names = [item]
        elif item in TYPE_NAMES:
            if types is None:
                from .column_types import column_types  # import muộn để tránh vòng lặp import
                types = column_types(df)
            names = types[item]
        else:
            missing.append(item)
            continue
        selected.extend(name for name in names if name not in selected)

    if missing:
        candidates = list(df.columns) + list(TYPE_NAMES)
        hints = [_suggest_column(col, candidates) for col in missing]
        raise KeyError(f"Không tìm thấy cột {missing}." + "".join(h for h in hints if h))
    return selected


def _suggest_column(name: object, available: Sequence[object]) -> str:
    """Gợi ý tên cột gần đúng, kể cả khi người dùng ghi tên gốc trước khi chuẩn hóa."""
    by_simplified = {_simplify(col): col for col in available}
    match = by_simplified.get(_simplify(name))
    if match is None:
        close = difflib.get_close_matches(_simplify(name), list(by_simplified), n=1, cutoff=0.6)
        match = by_simplified[close[0]] if close else None
    return f" Có phải ý bạn là {match!r}?" if match is not None else ""


def _simplify(name: object) -> str:
    """'Giá ($)' và 'gia' đều thành 'gia' để so khớp."""
    return re.sub(r"[^a-z0-9]+", "", strip_accents(str(name)).lower())


def as_list(value: Optional[Union[str, Sequence[str]]]) -> list[str]:
    """Đưa một chuỗi hoặc danh sách về dạng list (None -> list rỗng)."""
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt và các ký tự có dấu khác: 'Hà Nội' -> 'Ha Noi'."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))
