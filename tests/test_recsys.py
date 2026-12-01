"""Test cho leave_last_out (hệ gợi ý)."""

import warnings

import numpy as np
import pandas as pd
import pytest

import data_processing as dp


def split(df, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dp.SplitWarning)
        return dp.leave_last_out(df, "user", "time", **kwargs).tolist()


def events(rows):
    return pd.DataFrame(rows, columns=["user", "time", "item"])


# ---------- theo từng người ----------

def test_last_interaction_is_test_and_the_one_before_is_val():
    df = events([(1, 1, "a"), (1, 2, "b"), (1, 3, "c"), (1, 4, "d")])
    assert split(df, n_test=1, n_val=1) == ["train", "train", "val", "test"]
    assert split(df, n_test=2) == ["train", "train", "test", "test"]


def test_input_order_and_index_are_kept():
    df = events([(1, 4, "d"), (2, 2, "y"), (1, 1, "a"), (2, 1, "x"), (1, 2, "b")])
    df.index = ["r5", "r4", "r3", "r2", "r1"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", dp.SplitWarning)
        out = dp.leave_last_out(df, "user", "time", n_test=1)
    assert out.index.tolist() == ["r5", "r4", "r3", "r2", "r1"]
    assert out.tolist() == ["test", "test", "train", "train", "train"]


def test_basket_stays_together_or_is_split_by_row():
    df = events([(1, 1, "a"), (1, 2, "b"), (1, 2, "c"), (1, 2, "d")])           # giỏ cuối có 3 món
    assert split(df, n_test=1) == ["train", "test", "test", "test"]
    # Tách từng dòng: lấy dòng cuối theo thứ tự gốc, các dòng cùng giỏ còn lại bị loại (không lọt vào train)
    out = split(df, n_test=1, group_ties=False)
    assert out[3] == "test" and out[0] == "train" and pd.isna(out[1]) and pd.isna(out[2])


def test_rows_with_the_same_time_never_land_in_two_sets():
    # Tách từng dòng: val và test không được cùng thời điểm (không biết dòng nào xảy ra trước)
    df = events([(1, 1, "a"), (1, 2, "b"), (1, 3, "c"), (1, 3, "d"), (1, 3, "e")])
    out = split(df, n_test=1, n_val=1, group_ties=False)
    assert out[4] == "test" and out[1] == "val" and out[0] == "train"
    assert pd.isna(out[2]) and pd.isna(out[3])                  # cùng thời điểm với test: bị loại
    times = df["time"]
    labels = pd.Series(out)
    assert times[labels.eq("val")].max() < times[labels.eq("test")].min()
    assert times[labels.eq("train")].max() < times[labels.eq("val")].min()


def test_short_users_are_train_only_or_dropped_with_warning():
    df = events([(1, 1, "a"), (1, 2, "b"), (1, 3, "c"), (2, 1, "x")])
    with pytest.warns(dp.SplitWarning, match="1 người dùng không đủ"):
        out = dp.leave_last_out(df, "user", "time", n_test=1, n_val=1).tolist()
    assert out == ["train", "val", "test", "train"]
    assert pd.isna(split(df, n_test=1, n_val=1, short_users="drop")[3])


def test_min_train_requires_enough_history():
    df = events([(1, 1, "a"), (1, 2, "b"), (1, 3, "c")])
    assert split(df, n_test=1, min_train=2) == ["train", "train", "test"]
    assert split(df, n_test=1, min_train=3) == ["train", "train", "train"]      # không đủ: chỉ train


def test_new_items_only_skips_repeat_purchases_and_drops_later_rows():
    # Lần cuối là mua lại "a": test là món mới gần nhất ("c"); lần mua lại sau đó bị loại
    df = events([(1, 1, "a"), (1, 2, "b"), (1, 3, "c"), (1, 4, "a")])
    out = split(df, n_test=1, item="item", new_items_only=True)
    assert out[:3] == ["train", "train", "test"] and pd.isna(out[3])


def test_unseen_items_in_test_are_reported():
    df = events([(1, 1, "a"), (1, 2, "b"), (2, 1, "b"), (2, 2, "z")])            # "b" có trong train của người 2
    with pytest.warns(dp.SplitWarning, match="1 / 2 dòng test có món chưa từng xuất hiện"):
        dp.leave_last_out(df, "user", "time", n_test=1, item="item")


# ---------- theo mốc thời gian chung ----------

def test_global_cutoff_never_puts_later_rows_in_train():
    df = events([(1, 1, "a"), (1, 5, "b"), (1, 6, "c"), (2, 2, "x"), (2, 3, "y"), (2, 7, "z")])
    out = split(df, test_from=5)
    assert out[:2] == ["train", "test"] and pd.isna(out[2])                     # chỉ giữ lần đầu sau mốc
    assert out[3:] == ["train", "train", "test"]
    assert split(df, test_from=5, n_test=None)[2] == "test"                      # giữ hết sau mốc


def test_global_cutoff_with_val_window():
    df = events([(1, 1, "a"), (1, 3, "b"), (1, 6, "c")])
    assert split(df, val_from=3, test_from=5, n_val=1) == ["train", "val", "test"]


def test_global_cutoff_short_user_future_rows_are_never_train():
    df = events([(1, 1, "a"), (1, 6, "b"), (2, 6, "x"), (2, 7, "y")])            # người 2 chưa có lịch sử
    out = split(df, test_from=5)
    assert out[:2] == ["train", "test"] and pd.isna(out[2]) and pd.isna(out[3])
    assert split(df, test_from=5, min_train=0)[2] == "test"                      # chấp nhận cold-start


def test_datetime_strings_work():
    df = pd.DataFrame({"user": [1, 1, 1], "time": ["2024-01-01", "2024-01-05", "2024-02-01"]})
    assert split(df, test_from="2024-01-15") == ["train", "train", "test"]
    assert split(df, n_test=1) == ["train", "train", "test"]


# ---------- lỗi ----------

def test_invalid_inputs_are_reported():
    df = events([(1, 1, "a"), (1, 2, "b")])
    with pytest.raises(KeyError, match="'uid'"):
        dp.leave_last_out(df, "uid", "time")
    with pytest.raises(ValueError, match="new_items_only"):
        dp.leave_last_out(df, "user", "time", new_items_only=True)
    with pytest.raises(ValueError, match="val_from"):
        dp.leave_last_out(df, "user", "time", val_from=1)
    with pytest.raises(ValueError, match="khác kiểu"):
        dp.leave_last_out(df, "user", "time", test_from="2024-01-01")
    with pytest.raises(ValueError, match="None"):
        dp.leave_last_out(df, "user", "time", n_test=None)
    with pytest.raises(ValueError, match="short_users"):
        dp.leave_last_out(df, "user", "time", short_users="keep")
    with pytest.raises(ValueError, match="ô trống"):
        dp.leave_last_out(events([(1, None, "a")]), "user", "time")
