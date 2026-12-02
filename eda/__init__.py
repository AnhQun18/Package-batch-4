"""EDA: Exploratory Data Analysis.

Các hàm trực quan hóa phân tích khám phá dữ liệu:
- plot_category_distribution: Phân phối tần suất cột phân loại (Top K + Other kèm count và %)
- plot_numeric_distribution: Histogram phân phối cột số kèm Mean, Median và các mốc Percentiles
- plot_binned_distribution: Ghép phân phối cột số thành các nhóm theo config và vẽ bar chart
- plot_temporal_distribution: Chuỗi thời gian tổng hợp (resample theo freq, agg = count/sum/mean...)
"""
from .plot_binned_distribution import plot_binned_distribution
from .plot_category_distribution import plot_category_distribution
from .plot_numeric_distribution import plot_numeric_distribution
from .plot_temporal_distribution import plot_temporal_distribution

__all__ = [
    "plot_binned_distribution",
    "plot_category_distribution",
    "plot_numeric_distribution",
    "plot_temporal_distribution",
]
