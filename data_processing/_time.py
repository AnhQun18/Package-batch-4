"""Hàm dùng chung nội bộ cho các cách chia theo thời gian: đọc mốc thời gian và độ dài.

Thời gian ghi theo một trong hai kiểu:
- Số nguyên: số thứ tự của kỳ (ngày, tuần, tháng... tùy dữ liệu). Độ dài cũng là số kỳ.
- Ngày tháng: độ dài ghi bằng số ngày (7), hoặc chuỗi "7D", "4W", "3M" (tháng theo lịch),
  "1Q" (quý), "1Y" (năm), hoặc thời lượng pandas như pd.Timedelta(days=7).
"""

from __future__ import annotations

import re
from typing import Optional, Union

import pandas as pd

from .splits import _day_number, _days

Moment = Union[int, pd.Timestamp]
Offset = Union[int, pd.DateOffset]

ONE_DAY = pd.Timedelta(days=1)
_CALENDAR_SPAN = re.compile(r"\s*(\d+)\s*([DWMQY])\s*", re.IGNORECASE)


def moment(value, name: str) -> tuple[Moment, bool]:
    """Mốc thời gian -> (giá trị, có phải ngày tháng không). Ngày tháng được bỏ phần giờ."""
    number = _day_number(value, name)
    if number is not None:
        return number, False
    try:
        return pd.Timestamp(value).normalize(), True
    except (TypeError, ValueError) as error:
        raise ValueError(f"`{name}` = {value!r} không phải số kỳ hay ngày tháng đọc được.") from error


def check_same_kind(kinds: dict[str, bool]) -> bool:
    """Mọi mốc phải cùng kiểu (cùng số kỳ hoặc cùng ngày tháng). Trả về True nếu là ngày tháng."""
    if len(set(kinds.values())) > 1:
        detail = ", ".join(f"`{name}` là {'ngày tháng' if is_date else 'số kỳ'}" for name, is_date in kinds.items())
        raise ValueError(f"Các mốc thời gian phải cùng kiểu: {detail}.")
    return next(iter(kinds.values()))


def offset(span, name: str, is_date: bool, allow_zero: bool = False) -> Optional[Offset]:
    """Độ dài -> số kỳ (kiểu số) hoặc pd.DateOffset (kiểu ngày tháng). 0 -> None nếu cho phép."""
    if span is None:
        return None
    number = _day_number(span, name)
    if number is not None:
        if number < 0 or (number == 0 and not allow_zero):
            raise ValueError(f"`{name}` phải lớn hơn 0, nhận được {span!r}.")
        if number == 0:
            return None
        return pd.DateOffset(days=number) if is_date else number
    if not is_date:
        raise ValueError(f"`{name}` = {span!r}: thời gian đang ghi bằng số kỳ, nên độ dài cũng phải là số kỳ.")
    if isinstance(span, str):
        match = _CALENDAR_SPAN.fullmatch(span)
        if match:
            n, unit = int(match.group(1)), match.group(2).upper()
            if n == 0:
                if allow_zero:
                    return None
                raise ValueError(f"`{name}` phải lớn hơn 0, nhận được {span!r}.")
            return {"D": pd.DateOffset(days=n), "W": pd.DateOffset(weeks=n), "M": pd.DateOffset(months=n),
                    "Q": pd.DateOffset(months=3 * n), "Y": pd.DateOffset(years=n)}[unit]
    if allow_zero and pd.Timedelta(span) == pd.Timedelta(0):
        return None
    return pd.DateOffset(days=_days(span, name))


def shift(t: Moment, off: Optional[Offset], k: int = 1) -> Moment:
    """t + k * off (off None = 0)."""
    if off is None or k == 0:
        return t
    if isinstance(off, int):
        return t + k * off
    return t + off * k


def one_unit(is_date: bool):
    """Một đơn vị nhỏ nhất: 1 ngày hoặc 1 kỳ."""
    return ONE_DAY if is_date else 1


def as_times(values: pd.Series, is_date: bool, name: str) -> pd.Series:
    """Cột thời gian của dữ liệu -> cùng kiểu với các mốc (ngày tháng bỏ giờ, hoặc số kỳ)."""
    if is_date:
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            raise ValueError(f"`{name}` là số, nhưng các mốc chia là ngày tháng. Hai bên phải cùng kiểu.")
        return pd.to_datetime(values).dt.normalize()
    if not pd.api.types.is_numeric_dtype(values):
        raise ValueError(f"`{name}` không phải số, nhưng các mốc chia là số kỳ. Hai bên phải cùng kiểu.")
    return values


def show(t: Moment) -> str:
    return t.date().isoformat() if isinstance(t, pd.Timestamp) else str(t)
