# coding=utf-8
"""Plot distribution of a categorical column."""
import matplotlib.pyplot as plt
import pandas as pd


def plot_category_distribution(df: pd.DataFrame, column: str, top_k=10, other_label='Other', **params):
    """Vẽ bar chart phân phối tần suất của cột phân loại (Top K + Other) kèm số lượng và tỷ lệ %.

    Parameters:
        df: DataFrame
            Dữ liệu đầu vào
        column: str
            Tên cột phân loại
        top_k: int
            Số lượng category nhiều nhất được giữ lại; phần còn lại gộp vào nhóm other_label.
            Nếu top_k = None thì hiển thị toàn bộ categories.
        other_label: str
            Tên nhãn của nhóm gộp phần còn lại. Mặc định 'Other'
        **params:
            figsize: Kích thước figure (w, h). Mặc định (12, 6)
            color: Màu của các thanh bar
    Returns:
        figure: Figure
        table: DataFrame (category, count, percentage)
    """
    counts = df[column].value_counts()
    if top_k is not None and len(counts) > top_k:
        other = counts.iloc[top_k:].sum()
        counts = pd.concat([counts.iloc[:top_k], pd.Series({other_label: other})])
    table = pd.DataFrame({'category': counts.index.astype(str), 'count': counts.values})
    table['percentage'] = table['count'] / table['count'].sum() * 100

    figure, ax = plt.subplots(figsize=params.get('figsize', (12, 6)))
    bars = ax.barh(table['category'], table['count'], color=params.get('color', None))
    ax.invert_yaxis()  # Category nhiều nhất ở trên cùng
    ax.bar_label(bars, labels=[f'{c:,} ({p:.1f}%)' for c, p in zip(table['count'], table['percentage'])], padding=3)
    ax.set_xlabel('Count')
    ax.set_title(f'Distribution of {column}')
    ax.margins(x=0.15)

    return figure, table
