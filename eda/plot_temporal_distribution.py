# coding=utf-8
"""Plot a metric aggregated over time."""
import pandas as pd

from ._common import DatasetError, _axes, _check_column, _normalize_freq, _title


def plot_temporal_distribution(df: pd.DataFrame, time_column: str, value_column=None, freq='D', agg='count', **params):
    """
        A function plot line of a metric aggregated (resampled) by time.
                Parameters:
                            df: DataFrame
                                Input data
                            time_column: str
                                Datetime column
                            value_column: str
                                Column to aggregate. If value_column = None, count rows
                            freq: str
                                Pandas resample frequency, e.g. 'D', 'W', 'M'/'ME' (month end), 'Q'/'QE', 'Y'/'YE'.
                                Legacy codes ('M', 'Q', 'Y') are mapped to the new ones automatically. Default 'D'
                            agg: str
                                Aggregation: 'count', 'sum', 'mean', 'median', ... Default 'count'
                            **params: The parameters of figure.
                                figsize: Tuple of figure size. Default (14,6)
                                ax: Existing matplotlib Axes to draw on (then figsize is not allowed)
                                title: None = automatic, "" = no title
                Returns:
                            figure: Figure
                            series: Series (aggregated value by period)
    """
    _check_column(df, time_column, "time_column")
    if value_column is not None:
        _check_column(df, value_column, "value_column")
    freq = _normalize_freq(freq)
    try:
        pd.tseries.frequencies.to_offset(freq)
    except Exception:
        raise DatasetError(f"freq {freq!r} không hợp lệ. Dùng mã tần suất pandas, vd 'D', 'W', 'ME', 'QE', 'YE'.") from None

    data = df.copy()
    try:
        data[time_column] = pd.to_datetime(data[time_column])
    except (ValueError, TypeError) as e:
        raise DatasetError(f"Cột '{time_column}' không chuyển được sang datetime: {str(e)[:100]}") from None
    data = data.dropna(subset=[time_column]).set_index(time_column)
    if value_column is None:
        series = data.resample(freq).size()
        agg = 'count'
    else:
        series = data[value_column].resample(freq).agg(agg)

    figure, ax, _ = _axes(params, (14, 6))
    ax.plot(series.index, series.values, marker='o')
    ax.set_xlabel(time_column)
    ax.set_ylabel(f'{agg} of {value_column}' if value_column else 'Count')
    ax.set_title(_title(params, f'{agg} by {freq}'))
    ax.grid(True, alpha=0.3)

    return figure, series
