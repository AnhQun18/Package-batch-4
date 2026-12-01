"""Dataset-independent chronological split.

``temporal_split`` knows nothing about Dunnhumby or ``SplitConfig``: pass the time column, the
boundaries and the label-window length. ``dataset.split_by_cutoff`` is the project wrapper.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd


class SplitError(ValueError):
    """Raised when the split arguments or the resulting parts are invalid."""


def temporal_split(
    frame: pd.DataFrame,
    time_col: str,
    boundaries: Sequence[Any],
    names: Sequence[str] = ("train", "val", "test"),
    gap: Any = 0,
    split_col: str = "split",
) -> dict[str, pd.DataFrame]:
    """Split ``frame`` chronologically on ``time_col``.

    Part ``i`` holds ``(boundaries[i-1], boundaries[i]]``; the first part is everything up to
    ``boundaries[0]`` and the last part everything after ``boundaries[-1]``. So
    ``len(names) == len(boundaries) + 1`` and ``boundaries`` must be strictly increasing.
    ``time_col`` may be numeric or datetime (``gap`` then a ``pd.Timedelta``).

    ``gap`` is the label-window length: raises ``SplitError`` when ``max(part_i) + gap`` passes
    ``min(part_{i+1})``, i.e. when a label window reaches into the next split. An empty part also
    raises. Returns ``{name: part}`` in chronological order; each part carries ``split_col``.
    """
    if time_col not in frame.columns:
        raise SplitError(f"Bảng thiếu cột {time_col!r}")
    if split_col in frame.columns:
        raise SplitError(f"Bảng đã có cột {split_col!r}; đổi split_col hoặc bỏ cột cũ")
    when = frame[time_col]
    is_time = pd.api.types.is_numeric_dtype(when) or pd.api.types.is_datetime64_any_dtype(when)
    if not is_time or pd.api.types.is_bool_dtype(when):
        raise SplitError(f"Cột {time_col!r} phải là số hoặc datetime, nhận {when.dtype}")
    if when.isna().any():
        raise SplitError(f"Cột {time_col!r} có {int(when.isna().sum())} giá trị thiếu; lọc bỏ trước khi chia")
    if len(names) != len(boundaries) + 1:
        raise SplitError("names phải nhiều hơn boundaries đúng 1 phần tử")
    if len(set(names)) != len(names):
        raise SplitError("Tên các split không được trùng nhau")
    if any(b >= a for a, b in zip(boundaries[1:], boundaries[:-1])):
        raise SplitError("boundaries phải tăng ngặt")

    lows = [None, *boundaries]
    highs = [*boundaries, None]
    parts: dict[str, pd.DataFrame] = {}
    for name, low, high in zip(names, lows, highs):
        mask = pd.Series(True, index=frame.index)
        try:
            if low is not None:
                mask &= when > low
            if high is not None:
                mask &= when <= high
        except TypeError as exc:
            raise SplitError(f"Mốc {low if high is None else high!r} không so sánh được với cột {time_col!r} ({when.dtype}): {exc}") from None
        part = frame.loc[mask].assign(**{split_col: name}).reset_index(drop=True)
        if part.empty:
            raise SplitError(f"Split {name!r} không có dòng nào")
        parts[name] = part

    ordered = list(parts.values())
    for earlier, later in zip(ordered[:-1], ordered[1:]):
        last, first = earlier[time_col].max(), later[time_col].min()
        if gap and last + gap > first:
            raise SplitError(
                f"Cửa sổ nhãn của mốc {last} chồng sang mốc {first} của split kế tiếp"
            )
    return parts
