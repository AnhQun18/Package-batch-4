# coding=utf-8
"""Plot distribution of a categorical column."""
import pandas as pd

from ._common import DatasetError, _axes, _check_column, _title


def plot_category_distribution(df: pd.DataFrame, column: str, top_k=10, other_label='Other', dropna=True, **params):
    """Vẽ bar chart phân phối tần suất của cột phân loại (Top K + Other) kèm số lượng và tỷ lệ %.

    Parameters:
        df: DataFrame
            Dữ liệu đầu vào
        column: str
            Tên cột phân loại
        top_k: int
            Số lượng category nhiều nhất được giữ lại (>= 1); phần còn lại gộp vào nhóm other_label.
            Nếu top_k = None thì hiển thị toàn bộ categories.
        other_label: str
            Tên nhãn của nhóm gộp phần còn lại. Mặc định 'Other'
        dropna: bool
            True (mặc định): bỏ giá trị thiếu, phần trăm tính trên số dòng không thiếu.
            False: giá trị thiếu hiện thành category 'nan', phần trăm tính trên tổng số dòng.
        **params:
            figsize: Kích thước figure (w, h). Mặc định (12, 6)
            color: Màu của các thanh bar
            ax: Axes có sẵn để vẽ (khi đó không dùng figsize)
            title: None = tự động, "" = không tiêu đề
    Returns:
        figure: Figure
        table: DataFrame (category, count, percentage)
    """
    _check_column(df, column)
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise DatasetError(f"top_k phải là số nguyên >= 1 hoặc None, nhận {top_k!r}.")
    counts = df[column].value_counts(dropna=dropna)
    if top_k is not None and len(counts) > top_k:
        other = counts.iloc[top_k:].sum()
        counts = pd.concat([counts.iloc[:top_k], pd.Series({other_label: other})])
    table = pd.DataFrame({'category': [str(x) for x in counts.index], 'count': counts.values})
    table['percentage'] = table['count'] / table['count'].sum() * 100 if len(table) else []

    figure, ax, _ = _axes(params, (12, 6))
    bars = ax.barh(table['category'], table['count'], color=params.get('color', None))
    ax.invert_yaxis()  # Category nhiều nhất ở trên cùng
    ax.bar_label(bars, labels=[f'{c:,} ({p:.1f}%)' for c, p in zip(table['count'], table['percentage'])], padding=3)
    ax.set_xlabel('Count')
    ax.set_title(_title(params, f'Distribution of {column}'))
    ax.margins(x=0.15)

    return figure, table
