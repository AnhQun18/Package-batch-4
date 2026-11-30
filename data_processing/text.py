"""Làm sạch dữ liệu chữ và gộp các biến thể của cùng một giá trị category."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from ._utils import ColumnsArg, logger, resolve_columns, strip_accents

UNMATCHED_OPTIONS = ("keep", "missing", "replace")


def normalize_categories(
    df: pd.DataFrame,
    columns: ColumnsArg,
    mapping: dict[str, list[str]],
    ignore_case: bool = True,
    ignore_accents: bool = True,
    unmatched: str = "keep",
    replacement: Any = "Other",
) -> pd.DataFrame:
    """Gộp các cách viết khác nhau của cùng một giá trị về một tên chuẩn.

    Ví dụ mapping = {"Hà Nội": ["HN", "Ha Noi", "hanoi"], "TP.HCM": ["HCM", "Sài Gòn"]}.
    Tên chuẩn cũng tự được coi là một biến thể của chính nó.

    Tham số
    -------
    df : DataFrame đầu vào.
    columns : Cột cần chuẩn hóa (có thể nhiều cột dùng chung một mapping).
    mapping : dict {tên_chuẩn: [các biến thể]}.
    ignore_case : So khớp không phân biệt hoa thường.
    ignore_accents : So khớp không phân biệt dấu ("Ha Noi" khớp với "Hà Nội").
    unmatched : Xử lý giá trị không khớp biến thể nào:
        - "keep": giữ nguyên
        - "missing": đổi thành NaN
        - "replace": đổi thành `replacement`
    replacement : Giá trị thay thế khi unmatched="replace".
    """
    if unmatched not in UNMATCHED_OPTIONS:
        raise ValueError(f"unmatched phải là một trong {UNMATCHED_OPTIONS}")

    def match_key(value: str) -> str:
        key = re.sub(r"\s+", " ", unicodedata.normalize("NFC", value)).strip()
        if ignore_accents:
            key = strip_accents(key)
        return key.lower() if ignore_case else key

    lookup = {}
    for canonical, variants in mapping.items():
        for variant in [canonical, *variants]:
            lookup[match_key(variant)] = canonical

    def map_value(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        canonical = lookup.get(match_key(value))
        if canonical is not None:
            return canonical
        if unmatched == "missing":
            return np.nan
        if unmatched == "replace":
            return replacement
        return value

    df = df.copy()
    for col in resolve_columns(df, columns):
        original = df[col].astype(object)
        # Tính trên các giá trị khác nhau rồi tra lại: nhanh vì category thường ít giá trị.
        mapped = {value: map_value(value) for value in original.dropna().unique()}
        df[col] = original.map(mapped).where(original.notna(), original)
        both_missing = original.isna() & df[col].isna()
        changed = int(((original != df[col]) & ~both_missing).sum())
        logger.info("normalize_categories[%s]: đổi %d giá trị", col, changed)
    return df
