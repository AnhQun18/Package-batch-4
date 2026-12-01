"""Test cho vintage_split (chấm điểm tín dụng)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import data_processing as dp


def loans(start="2021-01-01", end="2024-12-31", per_month=3, seed=0):
    """Vài khoản vay mỗi tháng, giải ngân rải trong tháng."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, end, freq="MS")
    dates = [m + pd.Timedelta(days=int(d)) for m in months for d in rng.integers(0, 28, per_month)]
    return pd.Series(pd.to_datetime(dates))


def by_month(dates, labels):
    table = pd.DataFrame({"month": dates.dt.to_period("M"), "split": labels})
    return table.groupby("split", dropna=False)["month"].agg(["min", "max", "count"])


def split(dates, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dp.SplitWarning)
        return dp.vintage_split(dates, **kwargs)


# ---------- chia theo vintage ----------

def test_immature_vintages_are_excluded_and_test_is_the_newest_mature_period():
    dates = loans()
    out = split(dates, performance="12M", observed_until="2024-12-31", test="6M", val="6M")
    table = by_month(dates, out)
    assert str(table.loc["immature", "min"]) == "2024-01" and str(table.loc["immature", "max"]) == "2024-12"
    assert (str(table.loc["test", "min"]), str(table.loc["test", "max"])) == ("2023-07", "2023-12")
    assert (str(table.loc["val", "min"]), str(table.loc["val", "max"])) == ("2023-01", "2023-06")
    assert str(table.loc["train", "max"]) == "2022-12"


def test_a_vintage_is_never_split_across_sets():
    dates = loans()
    out = split(dates, performance="12M", observed_until="2024-12-31", test="6M", val="6M")
    per_month = pd.DataFrame({"m": dates.dt.to_period("M"), "s": out}).groupby("m")["s"].nunique()
    assert (per_month == 1).all()


def test_daily_vintage_checks_each_loan():
    dates = pd.Series(pd.to_datetime(["2023-12-30", "2024-01-02", "2023-06-01", "2022-06-01", "2021-06-01"]))
    out = split(dates, performance="12M", observed_until="2024-12-31", test="12M", vintage="D")
    assert out.tolist() == ["test", "immature", "test", "train", "train"]


def test_quarterly_vintages():
    dates = loans()
    out = split(dates, performance="12M", observed_until="2024-12-31", test="2Q", vintage="Q")
    assert set(dates[out == "test"].dt.to_period("Q").astype(str)) == {"2023Q3", "2023Q4"}


# ---------- gap, train_from ----------

def test_gap_leaves_vintages_out():
    dates = loans()
    out = split(dates, performance="12M", observed_until="2024-12-31", test="6M", gap="3M")
    table = by_month(dates, out)
    assert str(table.loc["train", "max"]) == "2023-03"                 # 04–06/2023 bỏ trống
    gap_rows = dates[out.isna()].dt.to_period("M").astype(str).unique().tolist()
    assert gap_rows == ["2023-04", "2023-05", "2023-06"]


def test_train_from_drops_old_vintages():
    dates = loans()
    out = split(dates, performance="12M", observed_until="2024-12-31", test="6M", train_from="2022-01-01")
    assert str(by_month(dates, out).loc["train", "min"]) == "2022-01"
    assert out[dates < "2022-01-01"].isna().all()


# ---------- val cùng thời kỳ ----------

def test_val_fraction_samples_in_time_and_is_reproducible():
    dates = loans(per_month=20)
    kwargs = dict(performance="12M", observed_until="2024-12-31", test="6M", val_fraction=0.25)
    a, b = split(dates, **kwargs), split(dates, **kwargs)
    pd.testing.assert_series_equal(a, b)
    in_time = a.isin(["train", "val"])
    assert abs((a[in_time] == "val").mean() - 0.25) < 0.01
    assert dates[a == "val"].max() < dates[a == "test"].min()


def test_val_fraction_is_stratified_by_label():
    dates = loans(per_month=20)
    bad = pd.Series((np.arange(len(dates)) % 10 == 0).astype(int), index=dates.index)    # 10% vỡ nợ
    out = split(dates, performance="12M", observed_until="2024-12-31", test="6M", val_fraction=0.3, labels=bad)
    rates = bad.groupby(out).mean()
    assert abs(rates["val"] - rates["train"]) < 0.01


# ---------- số kỳ ----------

def test_integer_periods():
    months = pd.Series(np.repeat(np.arange(1, 49), 2))                 # tháng 1..48, 2 khoản mỗi tháng
    out = split(months, performance=12, observed_until=48, test=6, val=6)
    first = pd.DataFrame({"m": months, "s": out}).groupby("s")["m"].agg(["min", "max"])
    assert first.loc["immature"].tolist() == [37, 48]
    assert first.loc["test"].tolist() == [31, 36] and first.loc["val"].tolist() == [25, 30]


# ---------- cảnh báo và lỗi ----------

def test_lengths_not_matching_vintages_are_reported():
    dates = loans()
    with pytest.warns(dp.SplitWarning, match="`test` = '10W' không khớp ranh giới vintage"):
        dp.vintage_split(dates, performance="12M", observed_until="2024-12-31", test="10W")


def test_missing_dates_get_nan():
    dates = pd.Series(pd.to_datetime(["2022-01-15", None, "2023-12-15"]))
    out = split(dates, performance="12M", observed_until="2024-12-31", test="12M")
    assert pd.isna(out.iloc[1]) and out.iloc[2] == "test"


def test_invalid_inputs_are_reported():
    dates = loans()
    base = dict(performance="12M", observed_until="2024-12-31", test="6M")
    with pytest.raises(ValueError, match="Chỉ dùng một"):
        dp.vintage_split(dates, val="6M", val_fraction=0.2, **base)
    with pytest.raises(ValueError, match="labels"):
        dp.vintage_split(dates, labels=dates.dt.month, **base)
    with pytest.raises(ValueError, match="Chưa vintage nào"):
        dp.vintage_split(dates, performance="10Y", observed_until="2024-12-31", test="6M")
    with pytest.raises(ValueError, match="test rỗng"):
        split(dates, performance="12M", observed_until="2024-12-31", test="2W")
    with pytest.raises(ValueError, match="cùng kiểu"):
        dp.vintage_split(pd.Series([1, 2, 3]), **base)
    with pytest.raises(ValueError, match="vintage"):
        dp.vintage_split(dates, vintage="H", **base)
