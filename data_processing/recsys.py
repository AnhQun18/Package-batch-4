"""Chia train / val / test cho hệ gợi ý (recommendation): giữ lại tương tác cuối của từng người.

Hai cách:
- Theo từng người (mặc định): mỗi người giữ `n_test` lần tương tác cuối làm test, `n_val` lần
  trước đó làm val, phần còn lại làm train ("leave-last-out").
- Theo mốc thời gian chung (`test_from`, `val_from`): mọi tương tác từ `test_from` trở đi là test.
  Chặt hơn, vì không người nào có dữ liệu train nằm sau thời điểm test của người khác.

    df["split"] = dp.leave_last_out(df, user="user_id", time="ts", n_test=1, n_val=1)
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from .splits import SplitWarning

SHORT_USER_OPTIONS = ("train", "drop")


def leave_last_out(
    df: pd.DataFrame,
    user: str,
    time: str,
    *,
    n_test: Optional[int] = 1,
    n_val: Optional[int] = 0,
    min_train: int = 1,
    group_ties: bool = True,
    short_users: str = "train",
    item: Optional[str] = None,
    new_items_only: bool = False,
    test_from=None,
    val_from=None,
) -> pd.Series:
    """Gắn "train" / "val" / "test" cho từng tương tác; dòng bị loại nhận NaN.

    Tham số
    -------
    df : Bảng tương tác, mỗi dòng một lần người dùng tương tác với một món.
    user, time : Tên cột người dùng và cột thời gian (ngày giờ hoặc số thứ tự).
    n_test, n_val : Số lần tương tác của mỗi người đưa vào test / val.
        Theo mốc thời gian chung: giữ `n_test` (`n_val`) lần đầu tiên sau mốc của mỗi người, phần
        còn lại sau mốc bị loại; None = giữ hết.
    min_train : Số lần tương tác tối thiểu trong train để người đó được đánh giá.
        0 = vẫn đánh giá người chưa có lịch sử (cold-start).
    group_ties : True = các dòng cùng người, cùng thời điểm (một giỏ hàng, một phiên) là MỘT lần
        tương tác và luôn nằm cùng một tập. False = tách từng dòng theo thứ tự gốc; các dòng cùng
        thời điểm với lần được giữ nhưng không được giữ thì bị loại.
    short_users : Người không đủ tương tác (thiếu `n_test` + `n_val` lần để giữ lại, hoặc train
        dưới `min_train`): "train" = chỉ dùng để train, không đánh giá; "drop" = loại hẳn.
        Theo mốc thời gian chung, dữ liệu sau mốc của họ luôn bị loại (không đưa tương lai vào train).
    item : Tên cột món. Cần khi `new_items_only=True`. Có cột này thì hàm cảnh báo món trong
        val / test chưa từng xuất hiện trong train (lọc cộng tác không gợi ý được).
    new_items_only : True = chỉ lấy làm val / test những lần người đó gặp món MỚI với họ (bỏ qua
        mua lại). Tương tác sau mốc của người đó mà không thuộc val / test bị loại.
    test_from, val_from : Mốc thời gian chung. Có `test_from` thì: test từ `test_from`, val từ
        `val_from` đến trước `test_from`, train trước `val_from` (không có `val_from`: trước `test_from`).

    Trả về
    ------
    pd.Series cùng index với `df`.
    """
    _check(df, user, time, item, n_test, n_val, min_train, short_users, new_items_only, test_from, val_from)
    times = df[time]
    if not pd.api.types.is_numeric_dtype(times):
        times = pd.to_datetime(times)
    data = pd.DataFrame({"user": df[user].to_numpy(), "time": times.to_numpy()})
    data["order"] = np.arange(len(df))
    if item is not None:
        data["item"] = df[item].to_numpy()
    data = data.sort_values(["user", "time", "order"])

    if test_from is None:
        labels, short = _by_user(data, n_test, n_val, min_train, group_ties, new_items_only)
        future_rows = pd.Series(False, index=data.index)
    else:
        labels, short, future_rows = _by_global_time(data, n_test, n_val, min_train, group_ties,
                                                     _moment_like(data["time"], test_from, "test_from"),
                                                     _moment_like(data["time"], val_from, "val_from"))
    if short:
        in_short = data["user"].isin(short)
        if short_users == "drop":
            labels[in_short] = np.nan
        else:
            labels[in_short & ~future_rows] = "train"
            labels[in_short & future_rows] = np.nan
        what = "chỉ dùng để train, không đánh giá" if short_users == "train" else "bị loại hẳn"
        warnings.warn(f"{len(short)} người dùng không đủ tương tác cho train / val / test, {what}.",
                      SplitWarning, stacklevel=2)

    result = pd.Series(labels.sort_index().to_numpy(), index=df.index, dtype=object)
    if item is not None:
        _warn_unseen_items(df[item], result)
    return result


def _by_user(data, n_test, n_val, min_train, group_ties, new_items_only):
    labels = pd.Series(np.nan, index=data.index, dtype=object)
    pool = data[~data.duplicated(["user", "item"])] if new_items_only else data
    users = pd.Series(data["user"].unique())
    enough = pd.Series(True, index=users.index)

    # Chọn từng tập từ mới đến cũ: test là n_test lần cuối; val chỉ chọn trong các lần xảy ra
    # HẲN TRƯỚC test; train hẳn trước val. Nhờ vậy các dòng cùng thời điểm không bao giờ nằm ở
    # hai tập khác nhau, kể cả khi tách từng dòng (group_ties=False).
    for name, n in (("test", n_test), ("val", n_val)):
        if n == 0:
            continue
        rank = _event_rank(pool, group_ties, newest_first=True)          # 1 = lần gần nhất còn lại
        chosen = rank.index[rank <= n]
        labels[chosen] = name
        picked = rank[rank <= n].groupby(pool.loc[chosen, "user"]).max()
        enough &= users.map(picked).fillna(0).to_numpy() >= n
        earliest = data.loc[chosen].groupby("user")["time"].min()
        pool = pool[pool["time"] < pool["user"].map(earliest)]

    # Mốc của từng người = lần sớm nhất được giữ. Trước mốc là train; từ mốc trở đi mà không được
    # giữ (mua lại, hoặc dòng cùng thời điểm khi tách từng dòng) bị loại để không rò rỉ.
    boundary = data["user"].map(data.loc[labels.notna()].groupby("user")["time"].min())
    labels[boundary.isna() | (data["time"] < boundary)] = "train"

    trained = _count_events(data[labels == "train"], group_ties)
    enough &= users.map(trained).fillna(0).to_numpy() >= min_train
    return labels, set(users[~enough])


def _by_global_time(data, n_test, n_val, min_train, group_ties, test_from, val_from):
    if val_from is not None and not val_from < test_from:
        raise ValueError("`val_from` phải trước `test_from`.")
    train_until = val_from if val_from is not None else test_from
    t = data["time"]
    labels = pd.Series(np.nan, index=data.index, dtype=object)
    labels[t < train_until] = "train"
    windows = [("test", t >= test_from, n_test)]
    if val_from is not None:
        windows.append(("val", (t >= val_from) & (t < test_from), n_val))
    for name, window, limit in windows:
        rows = data[window]
        if limit is None:
            labels[rows.index] = name
        else:
            rank = _event_rank(rows, group_ties, newest_first=False)       # 1 = lần đầu sau mốc
            labels[rank.index[rank <= limit]] = name

    trained = _count_events(data[labels == "train"], group_ties)
    users = pd.Series(data["user"].unique())
    short = set(users[users.map(trained).fillna(0) < min_train])
    return labels, short, t >= train_until


def _event_rank(rows: pd.DataFrame, group_ties: bool, newest_first: bool) -> pd.Series:
    """Thứ tự lần tương tác trong từng người, 1 = gần nhất (newest_first) hoặc sớm nhất."""
    if rows.empty:
        return pd.Series(dtype=float)
    if group_ties:
        return rows.groupby("user")["time"].rank(method="dense", ascending=not newest_first)
    ordered = rows.sort_values(["user", "time", "order"], ascending=[True, not newest_first, not newest_first])
    return ordered.groupby("user").cumcount().add(1).astype(float).reindex(rows.index)


def _count_events(rows: pd.DataFrame, group_ties: bool) -> pd.Series:
    if rows.empty:
        return pd.Series(dtype=float)
    return _event_rank(rows, group_ties, newest_first=False).groupby(rows["user"]).max()


def _warn_unseen_items(items: pd.Series, labels: pd.Series) -> None:
    seen = set(items[labels == "train"])
    for name in ("val", "test"):
        part = items[labels == name]
        unseen = int((~part.isin(seen)).sum())
        if unseen:
            warnings.warn(f"{unseen} / {len(part)} dòng {name} có món chưa từng xuất hiện trong train: "
                          "lọc cộng tác không gợi ý được các món này.", SplitWarning, stacklevel=3)


def _moment_like(times: pd.Series, value, name: str):
    """Mốc cùng kiểu với cột thời gian (số hoặc ngày tháng)."""
    if value is None:
        return None
    numeric_times = pd.api.types.is_numeric_dtype(times)
    numeric_value = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if numeric_times != numeric_value:
        raise ValueError(f"`{name}` = {value!r} khác kiểu với cột thời gian "
                         f"({'số' if numeric_times else 'ngày tháng'}).")
    return value if numeric_times else pd.Timestamp(value)


def _check(df, user, time, item, n_test, n_val, min_train, short_users, new_items_only, test_from, val_from):
    for name in (user, time, item):
        if name is not None and name not in df.columns:
            raise KeyError(f"Không có cột {name!r} trong dữ liệu.")
    per_user = test_from is None
    for name, value in (("n_test", n_test), ("n_val", n_val)):
        if value is None:
            if per_user:
                raise ValueError(f"`{name}` = None chỉ dùng được khi chia theo mốc thời gian chung (`test_from`).")
        elif not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"`{name}` phải là số nguyên >= 0, nhận được {value!r}.")
    if per_user and n_test == 0:
        raise ValueError("`n_test` phải >= 1.")
    if not isinstance(min_train, (int, np.integer)) or min_train < 0:
        raise ValueError(f"`min_train` phải là số nguyên >= 0, nhận được {min_train!r}.")
    if short_users not in SHORT_USER_OPTIONS:
        raise ValueError(f"`short_users` phải là một trong {SHORT_USER_OPTIONS}, nhận được {short_users!r}.")
    if new_items_only and item is None:
        raise ValueError("`new_items_only=True` cần cột món: truyền `item=`.")
    if new_items_only and not per_user:
        raise ValueError("`new_items_only` chỉ dùng khi chia theo từng người (không có `test_from`).")
    if val_from is not None and test_from is None:
        raise ValueError("`val_from` cần đi cùng `test_from`.")
    if df[time].isna().any():
        raise ValueError(f"Cột {time!r} có ô trống: không xếp được thứ tự tương tác.")
