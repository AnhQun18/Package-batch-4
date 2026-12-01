"""Test cho backtest_split / backtest_indices (dự báo chuỗi thời gian)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import data_processing as dp


def no_warning(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error", dp.SplitWarning)
        return call()


# ---------- cửa sổ mở rộng (mặc định) ----------

def test_expanding_folds_end_at_end_and_tile_the_test_periods():
    folds = no_warning(lambda: dp.backtest_split(start=1, end=100, horizon=7, n_folds=3))
    assert folds[["train_start", "train_end", "test_start", "test_end"]].values.tolist() == [
        [1, 79, 80, 86], [1, 86, 87, 93], [1, 93, 94, 100]]
    assert (folds["role"] == "backtest").all() and folds["fold"].tolist() == [1, 2, 3]


def test_all_possible_folds_when_n_folds_is_omitted():
    folds = dp.backtest_split(start=1, end=30, horizon=7)            # min_train mặc định = horizon
    assert folds["test_end"].tolist() == [16, 23, 30]
    assert (folds["train_end"] - folds["train_start"] + 1 >= 7).all()


# ---------- step ----------

def test_step_shorter_than_horizon_gives_overlapping_tests_without_warning():
    folds = no_warning(lambda: dp.backtest_split(start=1, end=100, horizon=7, step=1, n_folds=3))
    assert folds["test_end"].tolist() == [98, 99, 100] and folds["test_start"].tolist() == [92, 93, 94]


def test_step_longer_than_horizon_warns_about_untested_periods():
    with pytest.warns(dp.SplitWarning, match="không nằm trong test"):
        folds = dp.backtest_split(start=1, end=100, horizon=7, step=14, n_folds=2)
    assert folds["test_end"].tolist() == [86, 100]


# ---------- cửa sổ trượt ----------

def test_rolling_window_keeps_fixed_train_length():
    folds = dp.backtest_split(start=1, end=100, horizon=7, window=30, n_folds=3)
    assert (folds["train_end"] - folds["train_start"] + 1 == 30).all()
    assert folds["train_start"].tolist() == [50, 57, 64]


def test_rolling_window_drops_folds_without_a_full_window():
    with pytest.raises(ValueError, match="Chỉ tạo được 3 fold"):
        dp.backtest_split(start=1, end=50, horizon=7, window=25, n_folds=4)


# ---------- gap, val, holdout ----------

def test_gap_leaves_unknown_days_out_of_train_and_test():
    folds = dp.backtest_split(start=1, end=100, horizon=7, gap=2, n_folds=1)
    row = folds.iloc[0]
    assert (row.train_end, row.test_start, row.test_end) == (91, 94, 100)    # ngày 92, 93: dữ liệu về trễ


def test_val_is_the_end_of_each_train_period():
    folds = dp.backtest_split(start=1, end=100, horizon=7, val=14, gap=1, n_folds=2)
    for row in folds.itertuples():
        assert row.val_end - row.val_start + 1 == 14
        assert row.train_end + 1 == row.val_start and row.val_end + 2 == row.test_start


def test_holdout_is_untouched_by_backtest_folds():
    folds = dp.backtest_split(start=1, end=200, horizon=7, gap=3, holdout=28, n_folds=4)
    holdout = folds.iloc[-1]
    assert holdout.role == "holdout" and (holdout.test_start, holdout.test_end) == (173, 200)
    backtest = folds[folds["role"] == "backtest"]
    assert backtest["test_end"].max() == holdout.train_end        # không chạm khoảng gap của holdout
    assert len(backtest) == 4


# ---------- ngày tháng ----------

def test_month_horizon_on_daily_dates_follows_the_calendar():
    folds = dp.backtest_split(start="2023-01-01", end="2024-11-30", horizon="3M", n_folds=3)
    assert [d.strftime("%m-%d") for d in folds["test_start"]] == ["03-01", "06-01", "09-01"]
    assert [d.strftime("%m-%d") for d in folds["test_end"]] == ["05-31", "08-31", "11-30"]


def test_weekly_strings_and_timedelta_are_accepted():
    a = dp.backtest_split(start="2024-01-01", end="2024-06-30", horizon="2W", n_folds=2)
    b = dp.backtest_split(start="2024-01-01", end="2024-06-30", horizon=pd.Timedelta(days=14), n_folds=2)
    pd.testing.assert_frame_equal(a, b)


def test_integer_periods_work_for_monthly_series():
    folds = dp.backtest_split(start=1, end=36, horizon=3, n_folds=4, min_train=12)    # tháng 1..36
    assert folds["test_start"].tolist() == [25, 28, 31, 34]


# ---------- lỗi ----------

def test_invalid_inputs_are_reported():
    with pytest.raises(ValueError, match="cùng kiểu"):
        dp.backtest_split(start=1, end="2024-12-31", horizon=7)
    with pytest.raises(ValueError, match="phải sau"):
        dp.backtest_split(start=10, end=5, horizon=1)
    with pytest.raises(ValueError, match="n_folds"):
        dp.backtest_split(start=1, end=100, horizon=7, n_folds=0)
    with pytest.raises(ValueError, match="số ngày nguyên"):
        dp.backtest_split(start="2024-01-01", end="2024-06-30", horizon="36h")
    with pytest.raises(ValueError, match="số kỳ"):
        dp.backtest_split(start=1, end=100, horizon="1W")
    with pytest.raises(ValueError, match="Không tạo được fold nào"):
        dp.backtest_split(start=1, end=10, horizon=7)
    with pytest.raises(ValueError, match="holdout"):
        dp.backtest_split(start=1, end=20, horizon=7, holdout=18)


# ---------- backtest_indices ----------

def panel(days=60):
    dates = pd.date_range("2024-01-01", periods=days)
    return pd.DataFrame({"store": np.repeat(["A", "B"], days), "date": np.tile(dates, 2)})


def test_indices_cover_every_series_and_plug_into_sklearn():
    from sklearn.dummy import DummyRegressor
    from sklearn.model_selection import cross_val_score

    df = panel()
    folds = dp.backtest_split(start="2024-01-01", end="2024-02-29", horizon=7, n_folds=3, val=7)
    sets = dp.backtest_indices(df["date"], folds)
    first = sets[0]
    assert len(first["test"]) == 14 and len(first["val"]) == 14              # 7 ngày × 2 cửa hàng
    assert df["date"].iloc[first["train"]].max() < df["date"].iloc[first["val"]].min()
    cv = [(s["train"], s["test"]) for s in sets]
    scores = cross_val_score(DummyRegressor(), np.zeros((len(df), 1)), np.arange(len(df)), cv=cv)
    assert len(scores) == 3


def test_indices_report_type_mismatch():
    folds = dp.backtest_split(start="2024-01-01", end="2024-02-29", horizon=7, n_folds=2)
    with pytest.raises(ValueError, match="cùng kiểu"):
        dp.backtest_indices(pd.Series(range(60)), folds)
    with pytest.raises(ValueError, match="không có dòng nào"):
        dp.backtest_indices(pd.Series(pd.date_range("2025-01-01", periods=10)), folds)
