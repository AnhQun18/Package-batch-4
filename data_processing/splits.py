"""Chia train / validation / test theo thời gian cho bài toán propensity.

Bài toán propensity: tại mỗi mốc thời gian (cutoff) t, đặc trưng chỉ dùng dữ liệu đến hết ngày t,
nhãn = khách có phát sinh sự kiện (mua, quay lại, ...) trong H ngày sau t, tức khoảng (t, t + H].
Vì vậy không chia ngẫu nhiên từng dòng, mà chia **các cutoff** theo thời gian:
cutoff cũ để học, cutoff giữa để chọn mô hình, cutoff mới nhất để đánh giá cuối.

Thời gian ghi được theo hai kiểu, chọn một kiểu cho cả `start` và `end`:
- Số ngày nguyên (dữ liệu chỉ có cột "ngày thứ mấy", vd 1..711).
- Ngày tháng ("2024-07-01" hoặc pd.Timestamp). Bên trong hàm vẫn tính bằng số ngày,
  rồi trả kết quả về đúng dạng ngày tháng.
Độ dài (`horizon`, `val`, `test`, `spacing`) ghi bằng số ngày (7) hoặc chuỗi thời lượng ("7D", "16W").
"""

from __future__ import annotations

import warnings
from numbers import Integral, Real
from typing import Optional, Union

import pandas as pd

Moment = Union[int, str, pd.Timestamp]
Span = Union[int, str, pd.Timedelta]
SPLIT_NAMES = ("train", "val", "test")


class SplitWarning(UserWarning):
    """Cách chia hợp lệ nhưng có thể không như người dùng nghĩ (bỏ sót ngày nhãn, độ dài bị làm tròn).

    Muốn coi đây là lỗi:
        warnings.simplefilter("error", dp.SplitWarning)
    """


def to_day_index(dates: pd.Series, origin: Optional[Moment] = None) -> pd.Series:
    """Đổi cột ngày giờ thành số ngày nguyên (ngày `origin` = 1).

    Bỏ phần giờ trong ngày: mọi giao dịch trong cùng một ngày có cùng số ngày, nên
    "đến hết ngày cutoff" và "từ ngày hôm sau" tính đúng như với dữ liệu chỉ có số ngày.
    Nếu dữ liệu có múi giờ, hãy đổi về giờ địa phương của cửa hàng trước khi gọi hàm này.

    Tham số
    -------
    dates : Cột ngày giờ (hoặc chuỗi đọc được thành ngày giờ).
    origin : BẮT BUỘC. Ngày được đánh số 1, cố định cho cả dự án (vd "2024-01-01"). Không lấy
        theo ngày sớm nhất của dữ liệu, vì mỗi lô dữ liệu (train, lô mới lúc chạy thật) sẽ có
        ngày sớm nhất khác nhau, cùng một ngày sẽ ra số khác nhau và lệch với cutoff.
    """
    if origin is None:
        raise ValueError(
            "to_day_index cần `origin`: ngày được đánh số 1, cố định cho cả dự án, "
            "vd to_day_index(df['order_time'], origin='2024-01-01'). Lấy theo ngày sớm nhất "
            "của dữ liệu sẽ đánh số khác nhau giữa các lô (train, dữ liệu mới) và lệch với cutoff."
        )
    days = pd.to_datetime(dates).dt.normalize()
    return (days - pd.Timestamp(origin).normalize()).dt.days + 1


def temporal_split(
    start: Moment,
    end: Moment,
    horizon: Span = 7,
    val: Span = "14W",
    test: Span = "16W",
    spacing: Optional[Span] = None,
) -> dict[str, list]:
    """Chia các cutoff thành train / val / test theo thời gian.

    Lưới cutoff: start, start + spacing, ... đến cutoff cuối cùng còn đủ H ngày nhãn
    (cutoff + horizon <= end). Test là các cutoff trong khoảng `test` cuối cùng, val là
    khoảng `val` ngay trước đó, train là phần còn lại từ `start`.

    Tham số
    -------
    start : Cutoff đầu tiên. Nên để sau giai đoạn khách mới gia nhập, khi mọi khách đã có
        đủ lịch sử (vd ngày 200 với bộ Dunnhumby).
    end : Ngày cuối cùng có dữ liệu.
    horizon : Độ dài cửa sổ nhãn H, tính bằng ngày.
    val, test : Độ dài thời gian của tập validation và test.
    spacing : Khoảng cách giữa hai cutoff. Mặc định bằng `horizon`, để các cửa sổ nhãn
        nối liền nhau và mỗi ngày làm nhãn đúng một lần. Nhỏ hơn `horizon` (vd cutoff mỗi
        ngày, nhãn 7 ngày) để có nhiều mẫu hơn: khi đó các cutoff cuối của train và của val
        có nhãn chồng sang tập sau bị bỏ, để không rò rỉ.

    Trả về
    ------
    {"train": [...], "val": [...], "test": [...]}: danh sách cutoff, cùng kiểu với `start`
    (số ngày nguyên hoặc pd.Timestamp).

    Báo lỗi (ValueError) nếu một tập rỗng, hoặc độ dài không phải số ngày nguyên (vd "36h").
    Cảnh báo (SplitWarning) khi cách chia hợp lệ nhưng dễ hiểu nhầm: `spacing` lớn hơn `horizon`
    (có ngày không bao giờ làm nhãn), `val` / `test` không chia hết cho `spacing` (độ dài bị làm
    tròn xuống), có cutoff bị bỏ vì nhãn chồng sang tập sau, hoặc vài ngày cuối trước `end`
    không được dùng làm nhãn.
    """
    start_day, end_day = _day_number(start, "start"), _day_number(end, "end")
    is_date = start_day is None
    if is_date != (end_day is None):
        raise ValueError("`start` và `end` phải cùng kiểu: cùng là số ngày, hoặc cùng là ngày tháng.")
    origin = pd.Timestamp(start).normalize() if is_date else None
    first, last = (0, (pd.Timestamp(end).normalize() - origin).days) if is_date else (start_day, end_day)

    H, step = _days(horizon, "horizon"), _days(spacing if spacing is not None else horizon, "spacing")
    n_val, n_test = _days(val, "val") // step, _days(test, "test") // step
    grid = list(range(first, last - H + 1, step))
    if n_val < 1 or n_test < 1:
        raise ValueError("`val` và `test` phải dài ít nhất bằng `spacing`.")
    _warn_if_unexpected(H, step, {"val": (val, n_val), "test": (test, n_test)})
    if len(grid) <= n_val + n_test:
        raise ValueError(f"Chỉ có {len(grid)} cutoff, không đủ cho {n_val} cutoff val và {n_test} cutoff test.")

    def show(day: int):
        return (origin + pd.Timedelta(days=day)).date().isoformat() if is_date else day

    unused = last - (grid[-1] + H)
    if unused:
        days_text = (f"ngày cuối {show(last)}" if unused == 1
                     else f"{unused} ngày cuối ({show(grid[-1] + H + 1)} đến {show(last)})")
        warnings.warn(f"{days_text.capitalize()} không được dùng làm nhãn, "
                      f"vì lưới cutoff cách nhau {step} ngày tính từ `start`. Muốn dùng hết: dời `start` thêm "
                      f"{unused} ngày, hoặc đặt `end` = {show(grid[-1] + H)}.", SplitWarning, stacklevel=2)

    split = {"train": grid[: -n_val - n_test], "val": grid[-n_val - n_test: -n_test], "test": grid[-n_test:]}
    # Nhãn của cutoff t là (t, t + H]: cutoff cuối của một tập không được có nhãn rơi vào sau
    # cutoff đầu của tập kế tiếp. Chỉ xảy ra khi spacing < horizon; bỏ các cutoff đó.
    dropped = {}
    for before, after in (("train", "val"), ("val", "test")):
        kept = [t for t in split[before] if t + H <= split[after][0]]
        if not kept:
            fix = "dời `start` sớm hơn" if before == "train" else "tăng `val`"
            raise ValueError(f"Không còn cutoff nào cho {before}: mọi cutoff đều có nhãn {H} ngày chồng sang "
                             f"{after} (bắt đầu {show(split[after][0])}). Hãy {fix} hoặc giảm `horizon`.")
        dropped[before] = len(split[before]) - len(kept)
        split[before] = kept
    if any(dropped.values()):
        warnings.warn(f"Cửa sổ nhãn {H} ngày dài hơn khoảng cách cutoff {step} ngày: đã bỏ {dropped['train']} "
                      f"cutoff cuối của train và {dropped['val']} cutoff cuối của val, vì nhãn của chúng chồng "
                      f"sang tập sau.", SplitWarning, stacklevel=2)
    if is_date:
        split = {k: [origin + pd.Timedelta(days=d) for d in v] for k, v in split.items()}
    return split


def split_of(cutoffs: pd.Series, split: dict[str, list]) -> pd.Series:
    """Gắn nhãn tập ("train" / "val" / "test") cho cột cutoff của bảng đặc trưng.

    Cutoff không thuộc tập nào nhận giá trị rỗng (NaN), để dễ phát hiện dòng bị lệch lưới.
    Báo lỗi nếu KHÔNG cutoff nào khớp: gần như chắc chắn cột cutoff khác kiểu với lưới
    (số ngày với ngày tháng) hoặc còn phần giờ trong ngày.
    """
    lookup = {t: name for name in SPLIT_NAMES for t in split.get(name, [])}
    tagged = cutoffs.map(lookup)
    present = cutoffs.notna()
    if present.any() and tagged[present].isna().all():
        sample, grid_sample = cutoffs[present].iloc[0], next(iter(lookup))
        raise ValueError(
            f"split_of: không cutoff nào khớp lưới. Cột cutoff có giá trị như {sample!r} "
            f"({type(sample).__name__}), lưới có giá trị như {grid_sample!r} ({type(grid_sample).__name__}). "
            "Kiểm tra hai bên cùng là số ngày hoặc cùng là ngày tháng, và cột ngày không còn giờ "
            "(dùng .dt.normalize())."
        )
    return tagged


def _warn_if_unexpected(horizon: int, step: int, lengths: dict) -> None:
    """Cảnh báo những cách chia hợp lệ nhưng dễ hiểu nhầm."""
    if step > horizon:
        warnings.warn(f"Cutoff cách nhau {step} ngày nhưng cửa sổ nhãn chỉ {horizon} ngày: {step - horizon} ngày "
                      "giữa hai cutoff không bao giờ được dùng làm nhãn. Để `spacing` = `horizon` nếu muốn dùng hết.",
                      SplitWarning, stacklevel=3)
    for name, (span, n) in lengths.items():
        days = _days(span, name)
        if days % step:
            warnings.warn(f"`{name}` = {span!r} ({days} ngày) không chia hết cho khoảng cách cutoff {step} ngày: "
                          f"thực tế dùng {n} cutoff ({n * step} ngày).", SplitWarning, stacklevel=3)


def _day_number(value, name: str) -> Optional[int]:
    """Số ngày nguyên, hoặc None nếu `value` không phải số (ngày tháng, chuỗi thời lượng).

    Nhận int, np.int64 và số thực không có phần lẻ như 711.0 (cột số ngày có ô trống bị pandas
    đọc thành float). Số thực có phần lẻ hoặc NaN thì báo lỗi.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    if isinstance(value, Integral):
        return int(value)
    if not float(value).is_integer():
        raise ValueError(f"`{name}` phải là số ngày nguyên, nhận được {value!r}.")
    return int(value)


def _days(span: Span, name: str) -> int:
    """Độ dài -> số ngày nguyên dương. Nhận 7, "7D", "16W", pd.Timedelta(days=7)."""
    number = _day_number(span, name)
    if number is not None:
        days = number
    else:
        delta = pd.Timedelta(span)
        if delta % pd.Timedelta(days=1):
            raise ValueError(f"`{name}` phải là số ngày nguyên, nhận được {span!r} "
                             f"({delta / pd.Timedelta(days=1):g} ngày).")
        days = delta.days
    if days <= 0:
        raise ValueError(f"`{name}` phải dài ít nhất 1 ngày, nhận được {span!r}.")
    return days
