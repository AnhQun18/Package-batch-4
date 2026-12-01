"""Chia train / val / test theo vintage cho bài toán chấm điểm tín dụng (dự đoán vỡ nợ).

Mỗi khoản vay có mốc riêng là ngày giải ngân. Nhãn (vỡ nợ hay không) chỉ biết chắc sau khi
khoản vay đã qua hết "cửa sổ quan sát" (performance window, vd 12 tháng). Vì vậy:
- khoản vay được gom theo vintage (tháng / quý giải ngân) và chia theo vintage, không tách một vintage;
- vintage chưa qua hết cửa sổ quan sát tính đến ngày chốt dữ liệu là "immature": không có nhãn;
- test là các vintage đã đủ nhãn gần nhất (out-of-time), giống lúc mô hình chấm khoản vay mới.

    df["split"] = dp.vintage_split(df["disbursed_at"], performance="12M",
                                   observed_until="2024-12-31", test="6M", val="6M")
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from ._time import check_same_kind, moment, offset, shift, show
from .splits import SplitWarning

VINTAGE_FREQS = ("D", "W", "M", "Q", "Y")


def vintage_split(
    origination: pd.Series,
    *,
    performance,
    observed_until,
    test,
    val=None,
    val_fraction: Optional[float] = None,
    labels: Optional[pd.Series] = None,
    gap=0,
    train_from=None,
    vintage: str = "M",
    random_state: int = 0,
) -> pd.Series:
    """Gắn "train" / "val" / "test" / "immature" cho từng khoản vay; khoản bị loại nhận NaN.

    Tham số
    -------
    origination : Ngày giải ngân (hoặc số thứ tự kỳ giải ngân, vd tháng thứ mấy) của từng khoản vay.
    performance : Cửa sổ quan sát nhãn, vd "12M": vỡ nợ trong 12 tháng sau giải ngân.
    observed_until : Ngày chốt dữ liệu (biết nhãn đến hết ngày này).
    test : Độ dài giai đoạn test out-of-time, tính trên các vintage đã đủ nhãn gần nhất.
    val : Độ dài giai đoạn val out-of-time, ngay trước test (trước cả `gap`).
    val_fraction : Thay cho `val`: lấy ngẫu nhiên tỉ lệ này của các khoản vay train làm val
        cùng thời kỳ (in-time validation). Có `labels` thì lấy phân tầng theo nhãn.
    labels : Nhãn của từng khoản vay, chỉ dùng để phân tầng khi lấy `val_fraction`.
    gap : Khoảng vintage bỏ trống giữa train (hoặc val) và phần sau nó, vd khi đổi chính sách cho vay.
    train_from : Bỏ các vintage giải ngân trước mốc này (vd trước khi đổi quy trình thẩm định).
    vintage : Cách gom vintage với ngày tháng: "M" (tháng, mặc định), "Q", "W", "Y", hoặc "D"
        (từng ngày, tức xét đủ nhãn cho từng khoản vay). Với số kỳ, mỗi giá trị là một vintage.
    random_state : Hạt giống ngẫu nhiên cho `val_fraction`.

    Độ dài ghi như `backtest_split`: số kỳ, hoặc với ngày tháng 30 (ngày), "4W", "12M", "1Q", "1Y".

    Trả về
    ------
    pd.Series cùng index với `origination`. "immature" = chưa đủ nhãn (dùng để chấm thử, không để học
    hay đánh giá). NaN = trước `train_from`, nằm trong `gap`, hoặc ngày giải ngân trống.
    """
    if val is not None and val_fraction is not None:
        raise ValueError("Chỉ dùng một trong `val` (out-of-time) hoặc `val_fraction` (cùng thời kỳ).")
    if val_fraction is not None and not 0 < val_fraction < 1:
        raise ValueError(f"`val_fraction` phải trong khoảng (0, 1), nhận được {val_fraction!r}.")
    if labels is not None and val_fraction is None:
        raise ValueError("`labels` chỉ dùng để phân tầng khi có `val_fraction`.")

    observed, observed_is_date = moment(observed_until, "observed_until")
    kinds = {"observed_until": observed_is_date}
    numeric = pd.api.types.is_numeric_dtype(origination) and not pd.api.types.is_bool_dtype(origination)
    kinds["origination"] = not numeric
    since = None
    if train_from is not None:
        since, kinds["train_from"] = moment(train_from, "train_from")
    is_date = check_same_kind(kinds)
    P = offset(performance, "performance", is_date)
    T = offset(test, "test", is_date)
    V = offset(val, "val", is_date)
    G = offset(gap, "gap", is_date, allow_zero=True)

    first, last = _vintage_bounds(origination, is_date, vintage)    # ngày đầu / ngày cuối của vintage
    result = pd.Series(np.nan, index=origination.index, dtype=object)
    has_date = first.notna()
    if not has_date.any():
        raise ValueError("`origination` không có giá trị nào.")

    mature = has_date & (last.map(lambda d: shift(d, P)) <= observed)
    result[has_date & ~mature] = "immature"
    if not mature.any():
        raise ValueError(f"Chưa vintage nào đủ {performance!r} để biết nhãn tính đến {show(observed)}.")

    # Ranh giới tính ngược từ vintage đủ nhãn gần nhất, theo mốc bên phải KHÔNG tính (ngày đầu
    # của khoảng kế tiếp) để độ dài theo tháng khớp đầu tháng. Vintage bị cắt đôi thì không lấy.
    unit = _unit(is_date)
    test_start = shift(last[mature].max() + unit, T, -1)
    is_test = mature & (first >= test_start)
    _warn_partial(first, last, mature, test_start, "test", test)
    if not is_test.any():
        raise ValueError(f"`test` = {test!r} ngắn hơn một vintage ({vintage!r}): test rỗng.")
    result[is_test] = "test"

    right = shift(first[is_test].min(), G, -1)          # train / val nằm trước mốc này
    if V is not None:
        val_start = shift(right, V, -1)
        is_val = mature & ~is_test & (first >= val_start) & (last < right)
        _warn_partial(first, last, mature & ~is_test, val_start, "val", val)
        if not is_val.any():
            raise ValueError(f"`val` = {val!r} ngắn hơn một vintage ({vintage!r}): val rỗng.")
        result[is_val] = "val"
        right = shift(first[is_val].min(), G, -1)

    is_train = mature & (last < right)
    if G is not None and (mature & result.isna() & (first < right) & (last >= right)).any():
        warnings.warn(f"`gap` = {gap!r} không khớp ranh giới vintage: vintage bị cắt đôi ở {show(right)} cũng "
                      "bị bỏ, nên khoảng trống thực tế dài hơn.", SplitWarning, stacklevel=2)
    if since is not None:
        is_train &= first >= since
    if not is_train.any():
        raise ValueError("Không còn vintage nào cho train: giảm `test`, `val`, `gap` hoặc dời `train_from` sớm hơn.")
    result[is_train] = "train"

    if val_fraction is not None:
        result[_sample(is_train, val_fraction, labels, random_state)] = "val"
    return result


def _vintage_bounds(origination: pd.Series, is_date: bool, vintage: str):
    if not is_date:
        return origination, origination
    freq = str(vintage).upper()
    if freq not in VINTAGE_FREQS:
        raise ValueError(f"`vintage` phải là một trong {VINTAGE_FREQS}, nhận được {vintage!r}.")
    dates = pd.to_datetime(origination).dt.normalize()
    if freq == "D":
        return dates, dates
    periods = dates.dt.to_period({"Y": "Y", "Q": "Q", "M": "M", "W": "W"}[freq])
    return periods.dt.start_time.dt.normalize(), periods.dt.end_time.dt.normalize()


def _unit(is_date: bool):
    return pd.Timedelta(days=1) if is_date else 1


def _warn_partial(first, last, pool, boundary, name, span) -> None:
    """Cảnh báo khi độ dài không khớp ranh giới vintage (vintage bị cắt đôi thì không lấy)."""
    if (pool & (first < boundary) & (last >= boundary)).any():
        warnings.warn(f"`{name}` = {span!r} không khớp ranh giới vintage: vintage bị cắt đôi ở {show(boundary)} "
                      f"không được đưa vào {name}, nên {name} thực tế ngắn hơn.", SplitWarning, stacklevel=3)


def _sample(is_train: pd.Series, fraction: float, labels: Optional[pd.Series], random_state: int) -> pd.Index:
    rng = np.random.default_rng(random_state)
    rows = is_train[is_train].index
    if labels is None:
        groups = [rows]
    else:
        strata = labels.reindex(rows)
        if strata.isna().any():
            raise ValueError("`labels` có ô trống ở các khoản vay train: không phân tầng được.")
        groups = [group.index for _, group in strata.groupby(strata)]
    chosen = []
    for group in groups:
        n = int(round(len(group) * fraction))
        if n:
            chosen.extend(rng.choice(np.asarray(group), size=n, replace=False))
    return pd.Index(chosen)
