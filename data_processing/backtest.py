"""Chia train / test kiểu backtest (rolling-origin) cho bài toán dự báo chuỗi thời gian.

Dự báo h kỳ tới (doanh số, nhu cầu, lưu lượng...) không đánh giá bằng một lần chia, mà dời
"mốc dự báo" (origin) nhiều lần: mỗi fold train trên dữ liệu đến hết mốc T, dự báo (T, T + h].
Kết quả trung bình qua nhiều fold cho biết mô hình có ổn định qua các giai đoạn hay không.

    folds = dp.backtest_split(start="2023-01-01", end="2024-12-31", horizon="4W", n_folds=6)
    for f in dp.backtest_indices(df["date"], folds):
        model.fit(X.iloc[f["train"]], y.iloc[f["train"]])
        score(model, X.iloc[f["test"]], y.iloc[f["test"]])
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from ._time import as_times, check_same_kind, moment, offset, one_unit, shift, show
from .splits import SplitWarning


def backtest_split(
    start,
    end,
    horizon,
    *,
    step=None,
    n_folds: Optional[int] = None,
    window=None,
    gap=0,
    val=None,
    holdout=None,
    min_train=None,
) -> pd.DataFrame:
    """Tạo các fold backtest, fold mới nhất kết thúc đúng ở `end` (hoặc ngay trước `holdout`).

    Tham số
    -------
    start, end : Kỳ đầu và kỳ cuối có dữ liệu (tính cả hai đầu). Cùng là số kỳ, hoặc cùng là ngày tháng.
    horizon : Số kỳ dự báo h. Test của mỗi fold là (mốc, mốc + h].
    step : Khoảng cách giữa hai mốc dự báo liên tiếp. Mặc định bằng `horizon`, để các đoạn test
        nối liền nhau. Nhỏ hơn `horizon`: các đoạn test chồng nhau (hợp lệ, mỗi fold là một mô hình riêng).
    n_folds : Số fold, lấy các mốc gần nhất. Bỏ trống = mọi fold tạo được.
    window : Bỏ trống = cửa sổ mở rộng (expanding: train từ `start` đến mốc). Có giá trị = cửa sổ
        trượt (rolling): train là `window` kỳ ngay trước mốc; fold nào không đủ `window` thì bỏ.
    gap : Khoảng giữa mốc (dữ liệu cuối cùng biết được) và kỳ dự báo đầu tiên, vd dữ liệu về trễ
        2 ngày thì `gap=2`. Các kỳ trong khoảng này không thuộc train cũng không thuộc test.
    val : Lấy `val` kỳ cuối của train mỗi fold làm validation (vd cho early stopping).
    holdout : Giữ đoạn `holdout` cuối cùng làm test chung, chỉ dùng một lần ở cuối. Mọi fold
        backtest kết thúc trước đoạn này (và trước khoảng `gap` của nó).
    min_train : Độ dài tối thiểu của phần train (không tính val). Mặc định bằng `horizon`.
        Fold ngắn hơn bị bỏ.

    Độ dài ghi bằng số kỳ, hoặc với ngày tháng: 7 (ngày), "7D", "4W", "3M" (tháng theo lịch),
    "1Q", "1Y".

    Trả về
    ------
    DataFrame mỗi dòng một fold, từ cũ đến mới: `fold`, `role` ("backtest" / "holdout"),
    `train_start`, `train_end`, (`val_start`, `val_end` nếu có `val`), `test_start`, `test_end`.
    Mọi mốc tính cả hai đầu. Dùng `backtest_indices` để lấy chỉ số dòng của từng fold.
    """
    start, start_is_date = moment(start, "start")
    end, end_is_date = moment(end, "end")
    is_date = check_same_kind({"start": start_is_date, "end": end_is_date})
    if end <= start:
        raise ValueError(f"`end` ({show(end)}) phải sau `start` ({show(start)}).")
    H = offset(horizon, "horizon", is_date)
    S = offset(step if step is not None else horizon, "step", is_date)
    W = offset(window, "window", is_date)
    G = offset(gap, "gap", is_date, allow_zero=True)
    V = offset(val, "val", is_date)
    M = offset(min_train, "min_train", is_date) if min_train is not None else H
    if n_folds is not None and (not isinstance(n_folds, (int, np.integer)) or n_folds < 1):
        raise ValueError(f"`n_folds` phải là số nguyên >= 1, nhận được {n_folds!r}.")
    unit = one_unit(is_date)

    def make_fold(test_right, length, role):
        """Fold có test là [test_right - length, test_right); None nếu không đủ dữ liệu.

        Mọi ranh giới tính theo mốc bên phải KHÔNG tính (ngày đầu của đoạn kế tiếp), nên độ dài
        theo tháng luôn khớp đầu tháng: [01/10, 01/01) đúng là 3 tháng.
        """
        test_start = shift(test_right, length, -1)
        known_right = shift(test_start, G, -1)              # dữ liệu biết được: trước mốc này
        train_start = start if W is None else shift(known_right, W, -1)
        if train_start < start:
            return None                                     # cửa sổ trượt chưa đủ dài
        train_right = shift(known_right, V, -1)
        if shift(train_start, M) > train_right:
            return None                                     # train quá ngắn
        fold = {"role": role, "train_start": train_start, "train_end": train_right - unit}
        if V is not None:
            fold.update(val_start=train_right, val_end=known_right - unit)
        fold.update(test_start=test_start, test_end=test_right - unit)
        return fold

    holdout_fold = None
    backtest_right = end + unit
    if holdout is not None:
        holdout_fold = make_fold(end + unit, offset(holdout, "holdout", is_date), "holdout")
        if holdout_fold is None:
            raise ValueError(f"Không đủ dữ liệu cho `holdout` = {holdout!r}: train trước nó ngắn hơn `min_train`"
                             f"{' hoặc `window`' if W is not None else ''}.")
        backtest_right = (holdout_fold["val_end"] if V is not None else holdout_fold["train_end"]) + unit

    folds = []
    while n_folds is None or len(folds) < n_folds:
        fold = make_fold(shift(backtest_right, S, -len(folds)), H, "backtest")
        if fold is None:
            break
        folds.append(fold)
    if not folds:
        raise ValueError("Không tạo được fold nào: dữ liệu quá ngắn so với `horizon`, `gap`, `min_train`"
                         f"{', `window`' if W is not None else ''}{', `holdout`' if holdout is not None else ''}.")
    if n_folds is not None and len(folds) < n_folds:
        raise ValueError(f"Chỉ tạo được {len(folds)} fold, không đủ {n_folds} fold. Giảm `n_folds`, `step`, "
                         f"`min_train`{' hoặc `window`' if W is not None else ''}.")

    if shift(backtest_right, S, -1) < shift(backtest_right, H, -1):
        warnings.warn(f"Mốc dự báo cách nhau ({step!r}) dài hơn `horizon` ({horizon!r}): có những kỳ không "
                      "nằm trong test của fold nào. Để `step` = `horizon` nếu muốn đánh giá liền mạch.",
                      SplitWarning, stacklevel=2)

    rows = folds[::-1] + ([holdout_fold] if holdout_fold else [])
    table = pd.DataFrame(rows)
    table.insert(0, "fold", range(1, len(table) + 1))
    return table


def backtest_indices(times: pd.Series, folds: pd.DataFrame) -> list[dict]:
    """Chỉ số dòng (vị trí, dùng với .iloc) của train / val / test cho từng fold.

    `times` là cột thời gian của dữ liệu (nhiều chuỗi một lúc cũng được: mọi chuỗi chia theo cùng mốc).
    Trả về danh sách {"fold", "role", "train", ("val"), "test"}. Với sklearn:
        cv = [(f["train"], f["test"]) for f in dp.backtest_indices(df["date"], folds) if f["role"] == "backtest"]

    Báo lỗi nếu một tập của fold nào đó không có dòng nào (thường do khác kiểu thời gian).
    """
    is_date = isinstance(folds["train_start"].iloc[0], pd.Timestamp)
    t = as_times(times, is_date, "times").to_numpy()
    parts = ["train", "val", "test"] if "val_start" in folds else ["train", "test"]
    result = []
    for row in folds.to_dict("records"):
        fold = {"fold": row["fold"], "role": row["role"]}
        for part in parts:
            low, high = row[f"{part}_start"], row[f"{part}_end"]
            if is_date:
                low, high = np.datetime64(low), np.datetime64(high)
            index = np.flatnonzero((t >= low) & (t <= high))
            if index.size == 0:
                raise ValueError(f"Fold {row['fold']}: {part} ({show(row[f'{part}_start'])} -> "
                                 f"{show(row[f'{part}_end'])}) không có dòng nào. Kiểm tra cột thời gian có "
                                 "cùng kiểu và cùng khoảng với các mốc chia.")
            fold[part] = index
        result.append(fold)
    return result
