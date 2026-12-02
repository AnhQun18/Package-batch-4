# coding=utf-8
"""Plot a numeric distribution grouped into configurable bins as a bar chart."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from ._common import DatasetError, _axes, _check_column, _title


def _format_interval_label(interval: pd.Interval) -> str:
    left_br = "[" if interval.closed_left else "("
    right_br = "]" if interval.closed_right else ")"

    def _fmt(v: float) -> str:
        if np.isinf(v):
            return "-∞" if v < 0 else "+∞"
        if float(v).is_integer():
            return f"{int(v):,}"
        return f"{v:,.2f}"

    if np.isneginf(interval.left) and not np.isposinf(interval.right):
        op = "≤" if interval.closed_right else "<"
        return f"{op} {_fmt(interval.right)}"
    if np.isposinf(interval.right) and not np.isneginf(interval.left):
        op = "≥" if interval.closed_left else ">"
        return f"{op} {_fmt(interval.left)}"
    return f"{left_br}{_fmt(interval.left)}, {_fmt(interval.right)}{right_br}"


def _bin_by_mapping(
    values: pd.Series,
    groups: Mapping[str, tuple[float | None, float | None]],
    right: bool,
    include_lowest: bool,
) -> pd.Series:
    if not groups:
        raise DatasetError("bins (dict) không được rỗng.")

    group_names = list(groups.keys())
    assigned = pd.Series(pd.NA, index=values.index, dtype="object")

    for idx, (name, bounds) in enumerate(groups.items()):
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise DatasetError(
                f"Nhóm {name!r} phải có dạng (low, high), nhận {bounds!r}."
            )
        low, high = bounds
        low_val = -np.inf if low is None else float(low)
        high_val = np.inf if high is None else float(high)
        if low_val > high_val:
            raise DatasetError(f"Nhóm {name!r} có low ({low_val}) > high ({high_val}).")

        if right:
            low_ok = (values >= low_val) if (include_lowest and idx == 0) else (values > low_val)
            high_ok = values <= high_val
        else:
            low_ok = values >= low_val
            high_ok = (values <= high_val) if (include_lowest and idx == len(groups) - 1) else (values < high_val)

        mask = assigned.isna() & low_ok & high_ok
        assigned.loc[mask] = str(name)

    return pd.Categorical(assigned, categories=[str(n) for n in group_names], ordered=True)


def plot_binned_distribution(
    df: pd.DataFrame,
    column: str,
    bins: int | Sequence[float] | Mapping[str, tuple[float | None, float | None]] = 5,
    labels: Sequence[str] | None = None,
    *,
    strategy: str = "uniform",
    right: bool = True,
    include_lowest: bool = True,
    dropna: bool = True,
    missing_label: str = "Missing",
    orientation: str = "vertical",
    **params: Any,
):
    """Ghép phân phối cột số thành các nhóm theo config và vẽ biểu đồ cột (Bar Chart).

    Hỗ trợ 3 kiểu config `bins`:
    1. `dict` ánh xạ `{tên_nhóm: (low, high)}` (dùng `None` cho vô cực, vd `{"<25": (None, 25), "25-40": (25, 40), "40+": (40, None)}`).
    2. `list/tuple` các mốc cắt tăng ngặt (vd `[0, 100_000, 500_000, 1_000_000, float('inf')]`), kèm `labels` tùy chọn.
    3. `int` số lượng nhóm (>= 1), chia đều khoảng (`strategy="uniform"`) hoặc chia đều tần suất (`strategy="quantile"`).

    Parameters:
        df: DataFrame
            Dữ liệu đầu vào.
        column: str
            Tên cột số cần phân nhóm.
        bins: int | Sequence[float] | Mapping[str, tuple[float | None, float | None]]
            Cấu hình chia nhóm. Mặc định 5 nhóm đều nhau.
        labels: Sequence[str] | None
            Nhãn hiển thị cho từng nhóm (khi `bins` là int hoặc list mốc cắt). Mặc định None (tự sinh nhãn khoảng).
        strategy: str
            Cách chia khi `bins` là int: `"uniform"` (chia đều khoảng) hoặc `"quantile"` (chia đều số lượng). Mặc định `"uniform"`.
        right: bool
            True: khoảng đóng bên phải `(a, b]`; False: đóng bên trái `[a, b)`. Mặc định True.
        include_lowest: bool
            Bao gồm cả cận dưới của nhóm đầu (khi `right=True`) hoặc cận trên của nhóm cuối (khi `right=False`). Mặc định True.
        dropna: bool
            True (mặc định): bỏ giá trị thiếu/vô cùng; False: thêm cột `missing_label`.
        missing_label: str
            Tên nhóm cho giá trị thiếu khi `dropna=False`. Mặc định `"Missing"`.
        orientation: str
            Hướng biểu đồ cột: `"vertical"` (bar đứng, mặc định) hoặc `"horizontal"` (bar ngang).
        **params:
            figsize: Kích thước figure `(w, h)`. Mặc định `(12, 6)`.
            color: Màu cột bar. Mặc định `'steelblue'`.
            edgecolor: Màu viền cột bar. Mặc định `'white'`.
            ax: Axes có sẵn để vẽ (khi đó không dùng `figsize`).
            title: `None` = tự động, `""` = không tiêu đề.

    Returns:
        figure: Figure
        table: DataFrame (`group`, `count`, `percentage`)
    """
    _check_column(df, column)
    if not (
        pdt.is_numeric_dtype(df[column])
        and not pdt.is_bool_dtype(df[column])
        and not pdt.is_complex_dtype(df[column])
    ):
        raise DatasetError(f"Cột '{column}' phải là kiểu số (không phải bool/chuỗi), nhận {df[column].dtype}.")
    if strategy not in ("uniform", "quantile"):
        raise DatasetError(f"strategy phải là 'uniform' hoặc 'quantile', nhận {strategy!r}.")
    if orientation not in ("vertical", "horizontal"):
        raise DatasetError(f"orientation phải là 'vertical' hoặc 'horizontal', nhận {orientation!r}.")

    raw = df[column].replace([np.inf, -np.inf], np.nan)
    n_missing = int(raw.isna().sum())
    values = raw.dropna()
    if values.empty:
        raise DatasetError(f"Cột '{column}' không có giá trị số hữu hạn nào.")

    if isinstance(bins, Mapping):
        if labels is not None:
            raise DatasetError("Không truyền labels khi bins đã là dict {tên_nhóm: (low, high)}.")
        binned = _bin_by_mapping(values, bins, right=right, include_lowest=include_lowest)
    elif isinstance(bins, bool):
        raise DatasetError(f"bins không hợp lệ: {bins!r}.")
    elif isinstance(bins, (int, np.integer)):
        if bins < 1:
            raise DatasetError(f"bins phải >= 1, nhận {bins!r}.")
        if labels is not None and len(labels) != int(bins):
            raise DatasetError(f"Số lượng labels ({len(labels)}) phải bằng bins ({int(bins)}).")
        if strategy == "uniform":
            binned = pd.cut(
                values,
                bins=int(bins),
                labels=list(labels) if labels is not None else None,
                right=right,
                include_lowest=include_lowest,
            )
        else:
            try:
                binned = pd.qcut(
                    values,
                    q=int(bins),
                    labels=list(labels) if labels is not None else None,
                    duplicates="drop",
                )
            except ValueError as exc:
                raise DatasetError(f"Không chia quantile được với bins={bins}: {exc}") from None
    elif isinstance(bins, Sequence) and not isinstance(bins, (str, bytes)):
        edges = [float(x) for x in bins]
        if len(edges) < 2:
            raise DatasetError("bins (list mốc cắt) phải có ít nhất 2 phần tử.")
        if any(b <= a for a, b in zip(edges[:-1], edges[1:])):
            raise DatasetError("Các mốc cắt trong bins phải tăng ngặt.")
        if labels is not None and len(labels) != len(edges) - 1:
            raise DatasetError(
                f"Số lượng labels ({len(labels)}) phải bằng len(bins) - 1 ({len(edges) - 1})."
            )
        binned = pd.cut(
            values,
            bins=edges,
            labels=list(labels) if labels is not None else None,
            right=right,
            include_lowest=include_lowest,
        )
    else:
        raise DatasetError(f"bins phải là int, list mốc cắt hoặc dict nhóm, nhận {type(bins).__name__}.")

    counts = pd.Series(binned).value_counts(sort=False)
    group_labels = [
        _format_interval_label(idx) if isinstance(idx, pd.Interval) else str(idx)
        for idx in counts.index
    ]
    rows = [{"group": g, "count": int(c)} for g, c in zip(group_labels, counts.values)]
    if not dropna and n_missing > 0:
        rows.append({"group": str(missing_label), "count": n_missing})

    table = pd.DataFrame(rows)
    total = int(table["count"].sum())
    table["percentage"] = (table["count"] / total * 100.0) if total > 0 else 0.0

    color = params.get("color", "steelblue")
    edgecolor = params.get("edgecolor", "white")
    figure, ax, _ = _axes(params, (12, 6))

    if orientation == "vertical":
        bars = ax.bar(table["group"], table["count"], color=color, edgecolor=edgecolor, alpha=0.9)
        ax.bar_label(
            bars,
            labels=[f"{c:,}\n({p:.1f}%)" for c, p in zip(table["count"], table["percentage"])],
            padding=3,
            fontsize=9,
        )
        ax.set_xlabel(column)
        ax.set_ylabel("Count")
        ax.margins(y=0.18)
        if len(table) > 6 or any(len(str(g)) > 12 for g in table["group"]):
            ax.tick_params(axis="x", rotation=25)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    else:
        bars = ax.barh(table["group"], table["count"], color=color, edgecolor=edgecolor, alpha=0.9)
        ax.invert_yaxis()
        ax.bar_label(
            bars,
            labels=[f"{c:,} ({p:.1f}%)" for c, p in zip(table["count"], table["percentage"])],
            padding=3,
            fontsize=9,
        )
        ax.set_xlabel("Count")
        ax.set_ylabel(column)
        ax.margins(x=0.18)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    ax.set_title(_title(params, f"Grouped Distribution of '{column}'"), fontsize=13, fontweight="bold")
    return figure, table
