"""Test cho chia train / val / test theo thời gian (bài toán propensity)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import data_processing as dp


# ---------- temporal_split: số ngày nguyên ----------

def test_temporal_split_reproduces_dunnhumby_setup():
    # Bộ Dunnhumby: ngày 1..711, cutoff từ ngày 200, nhãn 7 ngày, val 14 tuần, test 16 tuần
    s = dp.temporal_split(start=200, end=711, horizon=7, val="14W", test="16W")
    assert s["train"] == list(range(200, 494 + 1, 7))      # 43 cutoff
    assert s["val"] == list(range(501, 592 + 1, 7))        # 14 cutoff
    assert s["test"] == list(range(599, 704 + 1, 7))       # 16 cutoff


def test_temporal_split_label_windows_tile_without_overlap():
    s = dp.temporal_split(start=200, end=711)
    cutoffs = s["train"] + s["val"] + s["test"]
    assert all(b - a == 7 for a, b in zip(cutoffs, cutoffs[1:]))   # mỗi ngày làm nhãn đúng một lần
    assert s["test"][-1] + 7 <= 711                                 # nhãn cuối vẫn nằm trong dữ liệu


def test_temporal_split_accepts_numpy_integers():
    s = dp.temporal_split(start=np.int64(200), end=np.int64(711))
    assert s["train"][0] == 200 and len(s["test"]) == 16


# ---------- temporal_split: ngày tháng ----------

def test_temporal_split_with_dates_matches_day_index_version():
    with pytest.warns(dp.SplitWarning, match="Ngày cuối 2024-12-31 không được dùng"):   # 366 ngày, lưới 7 ngày
        s = dp.temporal_split(start="2024-01-01", end="2024-12-31", horizon="7D", val="8W", test="8W")
    assert all(isinstance(t, pd.Timestamp) for part in s.values() for t in part)
    assert s["test"][-1] + pd.Timedelta(days=7) <= pd.Timestamp("2024-12-31")
    assert {t.dayofweek for part in s.values() for t in part} == {pd.Timestamp("2024-01-01").dayofweek}
    with pytest.warns(dp.SplitWarning):
        as_days = dp.temporal_split(start=1, end=366, horizon=7, val=56, test=56)   # cùng lịch, đánh số ngày
    assert [(t - pd.Timestamp("2024-01-01")).days + 1 for t in s["test"]] == as_days["test"]


# ---------- temporal_split: báo lỗi ----------

def test_temporal_split_rejects_mixed_types():
    with pytest.raises(ValueError, match="cùng kiểu"):
        dp.temporal_split(start=200, end="2024-12-31")


def test_temporal_split_drops_cutoffs_whose_labels_cross_into_next_set():
    # Cutoff mỗi ngày, nhãn 7 ngày: nhiều mẫu hơn, nhưng phải bỏ 6 cutoff cuối của train và của val
    with pytest.warns(dp.SplitWarning, match="đã bỏ 6 cutoff cuối của train và 6 cutoff cuối của val"):
        s = dp.temporal_split(start=200, end=711, horizon=7, spacing=1)
    assert s["train"][-1] + 7 == s["val"][0]        # nhãn train kết thúc đúng trước val
    assert s["val"][-1] + 7 == s["test"][0]         # nhãn val kết thúc đúng trước test
    assert s["test"][-1] + 7 == 711 and len(s["test"]) == 112


def test_temporal_split_rejects_set_emptied_by_overlap():
    with pytest.raises(ValueError, match="Không còn cutoff nào cho val"):
        dp.temporal_split(start=200, end=711, horizon=28, spacing=7, val="14D", test="16W")


def test_temporal_split_rejects_partial_days():
    with pytest.raises(ValueError, match=r"1\.5 ngày"):
        dp.temporal_split(start=200, end=711, horizon="36h")


def test_temporal_split_rejects_too_little_data():
    with pytest.raises(ValueError, match="không đủ"):
        dp.temporal_split(start=600, end=711, val="14W", test="16W")


# ---------- temporal_split: cảnh báo ----------

def test_temporal_split_standard_setup_has_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", dp.SplitWarning)        # có cảnh báo là test hỏng
        dp.temporal_split(start=200, end=711, horizon=7, val="14W", test="16W")


def test_temporal_split_warns_when_spacing_skips_label_days():
    with pytest.warns(dp.SplitWarning, match="không bao giờ được dùng làm nhãn"):
        s = dp.temporal_split(start=200, end=711, horizon=7, spacing=14)
    assert s["test"][-1] == 704                                # vẫn chia bình thường


def test_temporal_split_warns_when_last_days_are_unused():
    with pytest.warns(dp.SplitWarning, match=r"4 ngày cuối \(712 đến 715\).*`end` = 711"):
        s = dp.temporal_split(start=200, end=715)
    assert s["test"][-1] == 704


def test_temporal_split_warns_when_length_is_rounded_down():
    with pytest.warns(dp.SplitWarning, match=r"thực tế dùng 1 cutoff \(7 ngày\)"):
        s = dp.temporal_split(start=200, end=711, horizon=7, val="10D", test="16W")
    assert len(s["val"]) == 1


# ---------- to_day_index, split_of ----------

def test_to_day_index_drops_time_of_day():
    dates = pd.Series(["2024-01-01 23:59", "2024-01-02 00:01", "2024-01-08 12:00"])
    assert dp.to_day_index(dates, origin="2024-01-01").tolist() == [1, 2, 8]
    assert dp.to_day_index(dates, origin="2023-12-31").tolist() == [2, 3, 9]


def test_to_day_index_requires_fixed_origin():
    dates = pd.Series(pd.date_range("2024-01-01", periods=10))
    with pytest.raises(ValueError, match="origin"):
        dp.to_day_index(dates)
    # Cùng origin: lô dữ liệu mới giữ đúng số ngày như lúc tính trên toàn bộ dữ liệu
    full = dp.to_day_index(dates, origin="2024-01-01")
    batch = dp.to_day_index(dates.iloc[5:], origin="2024-01-01")
    assert batch.tolist() == full.iloc[5:].tolist() == [6, 7, 8, 9, 10]


def test_split_of_tags_feature_rows():
    s = dp.temporal_split(start=200, end=711)
    out = dp.split_of(pd.Series([200, 501, 704, 203]), s)
    assert out.tolist()[:3] == ["train", "val", "test"]
    assert pd.isna(out.iloc[3])                     # cutoff lệch lưới -> rỗng để dễ phát hiện


def test_split_of_rejects_cutoffs_that_never_match_the_grid():
    by_date = dp.temporal_split(start="2024-01-01", end="2024-12-30", val="8W", test="8W")
    with pytest.raises(ValueError, match="không cutoff nào khớp"):
        dp.split_of(pd.Series([1, 8]), by_date)                         # số ngày với lưới ngày tháng
    with pytest.raises(ValueError, match="normalize"):
        dp.split_of(pd.Series(pd.to_datetime(["2024-01-01 10:00"])), by_date)   # còn phần giờ
    assert dp.split_of(pd.Series(pd.to_datetime(["2024-01-01"])), by_date).tolist() == ["train"]


# ---------- số ngày kiểu float ----------

def test_temporal_split_accepts_whole_number_floats():
    day = pd.Series([1.0, np.nan, 711.0])                  # cột số ngày có ô trống -> pandas đọc thành float
    expected = dp.temporal_split(start=200, end=711)
    assert dp.temporal_split(start=200.0, end=day.max()) == expected
    assert dp.temporal_split(start=200, end=day.max()) == expected
    assert dp.temporal_split(start=200, end=711, horizon=7.0, val=98.0, test=112.0) == expected
    assert all(type(t) is int for part in expected.values() for t in part)


def test_temporal_split_rejects_fractional_or_missing_day_numbers():
    with pytest.raises(ValueError, match="số ngày nguyên"):
        dp.temporal_split(start=200.5, end=711)
    with pytest.raises(ValueError, match="số ngày nguyên"):
        dp.temporal_split(start=200, end=float("nan"))
    with pytest.raises(ValueError, match="số ngày nguyên"):
        dp.temporal_split(start=200, end=711, horizon=7.5)
