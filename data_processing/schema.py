"""Chuẩn hóa tên cột và chuyển chữ sang số."""

from __future__ import annotations

import re
from typing import Optional, Sequence

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from ._utils import ColumnsArg, logger, resolve_columns, strip_accents

DEFAULT_CURRENCY_SYMBOLS = ("$", "€", "£", "¥", "₫", "VND", "VNĐ", "USD", "EUR")
# Chú thích hay gặp ở dữ liệu lấy từ web / Wikipedia: "[4]", "[b]", "†", "‡", "*".
# Chúng không bao giờ là một phần của số nên luôn bị xóa trước khi đọc số.
FOOTNOTE_PATTERN = r"\[[^\]]*\]|[†‡*]"


def standardize_column_names(df: pd.DataFrame, remove_accents: bool = True) -> pd.DataFrame:
    """Đổi tên tất cả cột về dạng snake_case.

    Ví dụ: "Ngày Sinh " -> "ngay_sinh", "totalPrice($)" -> "total_price".
    Tên trùng sau khi chuẩn hóa sẽ được thêm hậu tố _2, _3, ...

    Tham số
    -------
    df : DataFrame cần đổi tên cột.
    remove_accents : True để bỏ dấu tiếng Việt trong tên cột.
    """
    new_names = _deduplicate_names([_to_snake_case(name, remove_accents) for name in df.columns])
    renamed = {old: new for old, new in zip(df.columns, new_names) if old != new}
    if renamed:
        logger.info("Đổi tên %d cột: %s", len(renamed), renamed)
    return df.set_axis(new_names, axis=1)


def to_numeric(
    df: pd.DataFrame,
    columns: ColumnsArg,
    thousands_sep: Optional[str] = ",",
    decimal_sep: str = ".",
    strip_symbols: Sequence[str] = DEFAULT_CURRENCY_SYMBOLS,
    percent_to_fraction: bool = False,
    accounting_negative: bool = True,
) -> pd.DataFrame:
    """Chuyển cột dạng chữ sang số, dọn ký hiệu tiền tệ, dấu phân cách, %, ...

    Chú thích kiểu "[4]", "[b]", "†", "‡", "*" luôn được bỏ: "$229,100,000[b]" -> 229100000.
    Giá trị không chuyển được sẽ thành NaN và số lượng được ghi log.

    Tham số
    -------
    df : DataFrame đầu vào.
    columns : Cột cần chuyển sang số.
    thousands_sep : Dấu phân cách hàng nghìn sẽ bị xóa ("," cho 1,234.5;
        "." cho kiểu Việt Nam 1.234,5). Để None nếu dữ liệu không có.
    decimal_sep : Dấu thập phân của dữ liệu gốc ("." hoặc ",").
    strip_symbols : Các ký hiệu/đơn vị cần xóa trước khi chuyển (tiền tệ, ...).
    percent_to_fraction : True thì "15%" -> 0.15; False thì "15%" -> 15.
    accounting_negative : True thì "(123)" được hiểu là -123 (kiểu kế toán).
    """
    df = df.copy()
    for col in resolve_columns(df, columns):
        if is_numeric_dtype(df[col]) and not is_bool_dtype(df[col]):
            continue
        original = df[col]
        converted = _parse_numeric_series(
            original, thousands_sep, decimal_sep, strip_symbols,
            percent_to_fraction, accounting_negative,
        )
        failed = int((original.notna() & converted.isna()).sum())
        if failed:
            logger.warning("to_numeric[%s]: %d giá trị không chuyển được -> NaN", col, failed)
        df[col] = converted
    return df


def _to_snake_case(name: object, remove_accents: bool) -> str:
    text = str(name).strip()
    if remove_accents:
        text = strip_accents(text)
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", text)  # camelCase -> camel_Case
    text = re.sub(r"[^\w]+", "_", text.lower())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed"


def _deduplicate_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    result = []
    for name in names:
        count = seen.get(name, 0) + 1
        seen[name] = count
        result.append(name if count == 1 else f"{name}_{count}")
    return result


def _numeric_parse_options(kwargs: dict) -> dict:
    defaults = {
        "thousands_sep": ",",
        "decimal_sep": ".",
        "strip_symbols": DEFAULT_CURRENCY_SYMBOLS,
        "percent_to_fraction": False,
        "accounting_negative": True,
    }
    unknown = set(kwargs) - set(defaults)
    if unknown:
        raise TypeError(f"Tham số không hợp lệ: {sorted(unknown)}")
    return {**defaults, **kwargs}


def _parse_numeric_series(
    series: pd.Series,
    thousands_sep: Optional[str],
    decimal_sep: str,
    strip_symbols: Sequence[str],
    percent_to_fraction: bool,
    accounting_negative: bool,
) -> pd.Series:
    # Xóa mọi ký hiệu và khoảng trắng trong MỘT lần quét (nhanh hơn nhiều so với từng ký hiệu).
    removable = "|".join([FOOTNOTE_PATTERN] + [re.escape(symbol) for symbol in strip_symbols] + [r"\s+"])
    text = series.astype("string").str.replace(removable, "", regex=True)

    if accounting_negative:
        text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)

    is_percent = text.str.endswith("%").fillna(False)
    text = text.str.rstrip("%")

    if thousands_sep:
        text = text.str.replace(thousands_sep, "", regex=False)
    if decimal_sep != ".":
        text = text.str.replace(decimal_sep, ".", regex=False)

    numbers = pd.to_numeric(text, errors="coerce").astype("float64")
    if percent_to_fraction:
        numbers = numbers.where(~is_percent.to_numpy(), numbers / 100)
    return numbers
