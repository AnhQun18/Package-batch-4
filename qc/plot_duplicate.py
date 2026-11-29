"""Data Quality: tỷ lệ dòng trùng theo từng feature hoặc định nghĩa trùng."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Sequence

import pandas as pd

from ._common import (Columns, DatasetError, _as_list, _bar_size, _check_df, _check_rate, _finish, _make_ax,
                      _no_data, _rate_bar, _select_columns)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["plot_duplicate"]


def plot_duplicate(df: pd.DataFrame, subset: Sequence[str] | Mapping[str, Sequence[str] | str] | str | None = None, *,
                   cols: Columns = None, exclude: Sequence[str] | None = None,
                   keep: str | bool = "first", min_rate: float | None = None,
                   threshold: float | None = None,
                   ax: Axes | None = None, figsize: tuple[float, float] | None = None,
                   title: str | None = None, **kwargs: Any) -> tuple[Figure, pd.DataFrame]:
    """Tỷ lệ giá trị trùng lặp theo từng feature hoặc theo một/nhiều định nghĩa "trùng".

    subset:
        - None (mặc định): kiểm tra và xuất tỷ lệ duplicate cho TẤT CẢ các feature (cột) trong df.
        - "all" | "full" | "toàn bộ dòng": kiểm tra trùng lặp trên toàn bộ các cột gộp lại.
        - list cột: kiểm tra trùng lặp trên tổ hợp các cột đó.
        - dict {tên: cột hoặc list cột}: so sánh nhiều định nghĩa trùng trong cùng một chart.
    cols/exclude: lọc bớt các feature khi subset=None.
    keep: "first" | "last" | False, như DataFrame.duplicated (False = tính cả dòng gốc là trùng).
    min_rate: chỉ hiển thị feature/định nghĩa có duplicate_rate >= mức này (0-1); None = hiện hết.
    threshold: feature/định nghĩa có duplicate_rate > ngưỡng (0-1) tô đỏ; None = không tô.
    title: None = tự động, "" = không tiêu đề. **kwargs chuyển cho seaborn.barplot (vd color).
    Trả về (Figure, bảng: feature, n_rows, n_duplicate, duplicate_rate, subset), sắp theo duplicate_rate giảm dần;
    có thêm cột bool `exceed` khi truyền threshold.
    """
    _check_df(df)
    _check_rate("threshold", threshold)
    _check_rate("min_rate", min_rate)
    if keep not in ("first", "last", False):
        raise DatasetError(f"keep phải là 'first', 'last' hoặc False, nhận {keep!r}.")

    if subset is None:
        selected = _select_columns(df, cols, exclude)
        defs = {c: [c] for c in selected}
    elif isinstance(subset, str) and subset.lower() in ("all", "full", "toàn bộ dòng"):
        defs = {"toàn bộ dòng": list(df.columns)}
    elif isinstance(subset, Mapping):
        if not subset:
            raise DatasetError("subset rỗng.")
        defs = {str(k): _as_list(v) for k, v in subset.items()}
    else:
        names = _as_list(subset)
        if not names:
            raise DatasetError("subset rỗng. Dùng subset=None để kiểm tra tất cả feature.")
        defs = {" + ".join(map(str, names)): names}

    for name, cols_list in defs.items():
        absent = [c for c in cols_list if c not in df.columns]
        if absent:
            raise DatasetError(f"subset '{name}' có cột không tồn tại: {absent}.")
        if not cols_list:
            raise DatasetError(f"subset '{name}' rỗng (DataFrame không có cột?).")

    n = len(df)
    rows = []
    for name, cols_list in defs.items():
        n_dup = int(df.duplicated(subset=cols_list, keep=keep).sum())
        rows.append({"feature": name, "n_rows": n, "n_duplicate": n_dup, "duplicate_rate": n_dup / n if n else 0.0})
    table = pd.DataFrame(rows, columns=["feature", "n_rows", "n_duplicate", "duplicate_rate"])
    table["subset"] = table["feature"]  # tương thích ngược

    if threshold is not None:
        table["exceed"] = table["duplicate_rate"] > threshold
    if min_rate is not None:
        table = table[table["duplicate_rate"] >= min_rate]
    if len(table) > 1:
        table = table.sort_values("duplicate_rate", ascending=False, kind="stable").reset_index(drop=True)

    fig, axis = _make_ax(ax, figsize, _bar_size(len(table)))
    if table.empty:
        _no_data(axis, "không có feature nào thỏa min_rate")
    else:
        _rate_bar(axis, table["feature"], table["duplicate_rate"], threshold, "tỷ lệ trùng", **kwargs)
    _finish(fig, axis, title, f"Duplicate · {n:,} dòng · keep={keep!r}", created=ax is None)
    return fig, table
