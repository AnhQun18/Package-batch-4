# coding=utf-8
"""Plot histogram distribution of a numeric column with mean and median."""
import numpy as np
import pandas as pd
from pandas.api import types as pdt

from ._common import DatasetError, _axes, _check_column, _title


def plot_numeric_distribution(df: pd.DataFrame, column: str, bins: int = 30,
                              percentiles: tuple[int, ...] = (5, 95), **params):
    """Vẽ Histogram phân phối của cột số kèm vạch mốc và thống kê Mean, Median, Percentiles.

    Parameters:
        df: DataFrame
            Dữ liệu đầu vào
        column: str
            Tên cột số cần vẽ
        bins: int
            Số lượng bin cho histogram. Mặc định 30
        percentiles: tuple
            Các mốc phân vị (0-100) vẽ thêm dưới dạng đường chấm. Mặc định (5, 95).
        **params:
            figsize: Kích thước figure (w, h). Mặc định (12, 6)
            color: Màu cột histogram. Mặc định 'skyblue'
            edgecolor: Màu viền cột histogram. Mặc định 'white'
            show_box: bool. Hiển thị hộp text thống kê tóm tắt. Mặc định True
            ax: Axes có sẵn để vẽ (khi đó không dùng figsize)
            title: None = tự động, "" = không tiêu đề
    Returns:
        figure: Figure
        stats: Series (count, mean, std, median, iqr, min, max, percentiles...)
    """
    _check_column(df, column)
    if not (pdt.is_numeric_dtype(df[column]) and not pdt.is_bool_dtype(df[column])
            and not pdt.is_complex_dtype(df[column])):
        raise DatasetError(f"Cột '{column}' phải là kiểu số (không phải bool/chuỗi), nhận {df[column].dtype}.")
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise DatasetError(f"bins phải là số nguyên >= 1, nhận {bins!r}.")
    if any(isinstance(p, bool) or not isinstance(p, (int, float, np.number)) or not 0 <= p <= 100 for p in percentiles):
        raise DatasetError(f"percentiles phải là các số trong [0, 100], nhận {percentiles!r}.")
    values = df[column].replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        raise DatasetError(f"Cột '{column}' không có giá trị số hữu hạn nào.")

    mean_val = float(values.mean())
    median_val = float(values.median())
    std_val = float(values.std())
    min_val = float(values.min())
    max_val = float(values.max())
    q25 = float(values.quantile(0.25))
    q75 = float(values.quantile(0.75))
    iqr_val = q75 - q25

    stats_dict = {
        'count': int(len(values)),
        'mean': mean_val,
        'std': std_val,
        'median': median_val,
        'iqr': iqr_val,
        'min': min_val,
        'max': max_val,
    }
    for p in percentiles:
        stats_dict[f'p{p}'] = float(values.quantile(p / 100))
    stats = pd.Series(stats_dict)

    color = params.get('color', 'steelblue')
    edgecolor = params.get('edgecolor', 'white')
    show_box = params.get('show_box', True)

    figure, ax, _ = _axes(params, (12, 6))
    counts, bin_edges, _ = ax.hist(values, bins=bins, color=color, edgecolor=edgecolor, alpha=0.85)

    # Vẽ vạch mean và median
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f"Mean: {mean_val:,.2f}")
    ax.axvline(median_val, color='green', linestyle='-', linewidth=2, label=f"Median: {median_val:,.2f}")

    # Vẽ các mốc percentiles
    for p in percentiles:
        p_val = stats[f'p{p}']
        ax.axvline(p_val, color='darkorange', linestyle=':', linewidth=1.5, label=f"p{p}: {p_val:,.2f}")

    # Text box ghi sẵn các thông số thống kê
    if show_box:
        info_text = (
            f"N = {len(values):,}\n"
            f"Mean = {mean_val:,.2f}\n"
            f"Std = {std_val:,.2f}\n"
            f"Median = {median_val:,.2f}\n"
            f"IQR = {iqr_val:,.2f}\n"
            f"Min = {min_val:,.2f}\n"
            f"Max = {max_val:,.2f}"
        )
        ax.text(
            0.97, 0.95, info_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='lightgray', alpha=0.9)
        )

    ax.set_xlabel(column)
    ax.set_ylabel('Frequency (Count)')
    ax.set_title(_title(params, f"Histogram Distribution of '{column}'"), fontsize=13, fontweight='bold')
    ax.legend(loc='upper left', frameon=True)
    ax.grid(True, linestyle='--', alpha=0.4)

    return figure, stats
