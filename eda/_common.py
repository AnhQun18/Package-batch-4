"""Hỗ trợ dùng chung cho các hàm eda: kiểm tra đầu vào, chuẩn hóa freq, lấy ax/title.

Nội bộ của package `eda`.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

try:  # khi nằm trong ds_kit dùng chung lỗi của dataset
    from ..dataset import DatasetError
except ImportError:  # chạy độc lập
    class DatasetError(ValueError):
        """Đầu vào không hợp lệ."""

# Mã tần suất cũ -> mã mới (pandas >= 2.2). "M" cho nhất quán với qc.plot_entity_coverage.
_FREQ_ALIASES = {"M": "ME", "Q": "QE", "Y": "YE", "A": "YE", "BM": "BME", "BQ": "BQE", "BY": "BYE"}


def _check_column(df: Any, column: Any, name: str = "column") -> None:
    if not isinstance(df, pd.DataFrame):
        raise DatasetError(f"Cần pandas DataFrame, nhận {type(df).__name__}.")
    if df.columns.has_duplicates:
        raise DatasetError(f"DataFrame có tên cột trùng: {df.columns[df.columns.duplicated()].tolist()}. Đổi tên trước.")
    if column not in df.columns:
        raise DatasetError(f"{name} {column!r} không tồn tại. Cột hiện có: {list(df.columns)}.")


def _normalize_freq(freq: str) -> str:
    """Chấp nhận cả mã cũ ("M", "Q", "Y") lẫn mới ("ME", "QE", "YE") trên mọi phiên bản pandas."""
    if not isinstance(freq, str) or not freq:
        raise DatasetError(f"freq phải là chuỗi mã tần suất pandas, nhận {freq!r}.")
    major, minor = (int(x) for x in pd.__version__.split(".")[:2])
    if (major, minor) >= (2, 2):
        return _FREQ_ALIASES.get(freq, freq)
    return {v: k for k, v in _FREQ_ALIASES.items() if k in ("M", "Q", "Y", "BM", "BQ", "BY")}.get(freq, freq)


def _axes(params: dict, default_size: tuple[float, float]):
    """Trả (figure, ax, created): dùng params['ax'] nếu có, nếu không tạo figure mới."""
    import matplotlib.pyplot as plt
    ax = params.get("ax")
    if ax is not None:
        if params.get("figsize") is not None:
            raise DatasetError("figsize chỉ dùng khi không truyền ax.")
        return ax.figure, ax, False
    fig, ax = plt.subplots(figsize=params.get("figsize", default_size))
    return fig, ax, True


def _title(params: dict, auto: str) -> str:
    """params['title']: None/không truyền = tự động, "" = không tiêu đề."""
    t = params.get("title")
    return auto if t is None else t
