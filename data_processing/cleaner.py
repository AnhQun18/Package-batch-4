"""Cleaner: khai báo các bước làm sạch, học trên train, áp dụng y hệt cho test / batch mới.

Ví dụ:
    cleaner = (
        Cleaner()
        .fix_numbers("gia")
        .merge_variants("thanh_pho", {"Hà Nội": ["HN"]})
        .remove_duplicates(key="ma_kh")
        .fill_missing("gia")
    )
    train = cleaner.fit_transform(train_raw)   # học median, ngưỡng, ... từ train
    test = cleaner.transform(test_raw)         # áp dụng đúng những gì đã học
    print(cleaner.report())

Ba điều làm Cleaner dễ dùng hơn tự viết pandas:
1. Các bước luôn chạy theo thứ tự đúng (xem STAGES), dù được thêm vào theo thứ tự nào.
2. Mọi thứ cần "học" (ngưỡng outlier, giá trị điền, cột bị xóa, cột cờ missing, cột tự
   nhận diện kiểu) đều học trên train, nên test luôn có cùng cấu trúc cột với train.
3. Có báo cáo: mỗi bước đã thay đổi những gì.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence, Union

import pandas as pd

from . import column_types, constraints, detect, duplicates, missing, outliers, schema, text
from .datetime_utils import parse_datetime
from ._utils import ColumnsArg, as_list, logger
from .report import Report, StepChange, describe_changes

# Thứ tự chạy cố định của các nhóm bước. Bước nhỏ hơn luôn chạy trước.
STAGES = {
    "names": 0,        # chuẩn hóa tên cột
    "text": 1,         # làm sạch chữ, "N/A" -> NaN
    "columns": 2,      # xóa cột vô dụng
    "types": 3,        # chuyển kiểu số / đúng-sai / ngày
    "sentinels": 4,    # giá trị quy ước là thiếu (-999, ...)
    "categories": 5,   # gộp biến thể
    "duplicates": 6,   # khử trùng (sau khi dữ liệu đã chuẩn hóa)
    "rules": 7,        # quy tắc nghiệp vụ
    "outliers": 8,
    "flags": 9,        # cột cờ missing (trước khi điền)
    "fill": 10,        # điền missing
}

ACTIONS = {"missing": "missing", "clip": "clip", "drop": "remove", "flag": "flag"}
RULE_ACTIONS = {"flag": "flag", "drop": "remove", "error": "raise"}
FILL_METHODS = ("auto", "mean", "median", "mode")

Number = Union[int, float]


@dataclass
class _Step:
    label: str
    stage: int
    apply: Callable[[pd.DataFrame, Any], pd.DataFrame]
    fit: Optional[Callable[[pd.DataFrame], Any]] = None
    state: Any = None


class Cleaner:
    """Chuỗi bước làm sạch dữ liệu. Mỗi phương thức thêm một bước và trả về chính Cleaner
    để nối tiếp được.

    Tham số `columns` của mọi bước nhận:
    - tên cột: "gia" hoặc ["gia", "so_luong"]
    - loại cột: "numeric", "categorical", "temporal", "boolean", "id", "text"
    - trộn cả hai: ["numeric", "thanh_pho"]
    - bỏ trống: mỗi bước tự chọn loại cột phù hợp (ghi trong mô tả từng bước)

    Tham số
    -------
    track_changes : True để ghi lại thay đổi của từng bước (xem bằng `report()`).
        Tắt đi với dữ liệu rất lớn để chạy nhanh hơn.
    """

    def __init__(self, track_changes: bool = True):
        self._steps: list[_Step] = []
        self._track_changes = track_changes
        self._fitted = False
        self._report: Optional[Report] = None
        self._type_overrides: dict[str, list[str]] = {}

    def set_types(self, **columns_by_type: ColumnsArg) -> "Cleaner":
        """Sửa phân loại cột khi tự đoán sai.

        Ví dụ: .set_types(id="ma_kh", categorical=["rating", "ma_buu_chinh"])

        Tham số
        -------
        **columns_by_type : loại=cột, với loại là một trong numeric, categorical,
            temporal, boolean, id, text.
        """
        column_types._normalize_overrides(columns_by_type)  # báo lỗi sớm nếu loại sai
        for type_name, cols in columns_by_type.items():
            self._type_overrides.setdefault(type_name, []).extend(as_list(cols))
        self._fitted = False
        return self

    # ------------------------------------------------------------------ chạy

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Học từ `df` (thường là tập train) và trả về `df` đã làm sạch."""
        return self._run(df, learn=True)

    def fit(self, df: pd.DataFrame) -> "Cleaner":
        """Chỉ học từ `df`, không cần lấy kết quả."""
        self._run(df, learn=True)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Làm sạch `df` (test / batch mới) bằng đúng những gì đã học từ train."""
        if not self._fitted:
            raise RuntimeError("Cleaner chưa học dữ liệu: hãy gọi fit_transform(train) trước.")
        return self._run(df, learn=False)

    def report(self) -> Report:
        """Báo cáo của lần chạy gần nhất. Dùng print(cleaner.report()) để xem."""
        if self._report is None:
            raise RuntimeError("Chưa có báo cáo: hãy chạy fit_transform/transform trước "
                               "(và để track_changes=True).")
        return self._report

    def __repr__(self) -> str:
        lines = ["Cleaner (thứ tự chạy):"]
        lines += [f"{n:>2}. {step.label}" for n, step in enumerate(self._ordered_steps(), 1)]
        return "\n".join(lines) if self._steps else "Cleaner (chưa có bước nào)"

    # ------------------------------------------------------- chuẩn hóa cơ bản

    def standardize_names(self) -> "Cleaner":
        """Đổi tên cột về snake_case, bỏ dấu: "Ngày Đặt" -> "ngay_dat".

        Bước này luôn chạy đầu tiên, nên các bước khác phải dùng TÊN MỚI.
        """
        return self._add("Chuẩn hóa tên cột", "names",
                         lambda df, _: schema.standardize_column_names(df))

    def clean_text(self, columns: ColumnsArg = None, case: Optional[str] = None) -> "Cleaner":
        """Làm sạch chữ: bỏ khoảng trắng thừa, chuẩn hóa Unicode tiếng Việt,
        đổi "N/A", "null", "-", "" ... thành NaN.

        Tham số
        -------
        columns : Cột cần làm sạch. Bỏ trống = mọi cột chữ.
        case : Đổi chữ hoa/thường: "lower", "upper", "title". Bỏ trống = giữ nguyên.
        """
        def fit(df):
            return None if columns is None else self._select(df, columns, ())

        def apply(df, selected):
            df = missing.standardize_missing(df, selected)
            return text.clean_text(df, selected, case=case)

        return self._add(f"Làm sạch chữ{_describe_columns(columns)}", "text", apply, fit)

    def drop_useless_columns(self, keep: ColumnsArg = None) -> "Cleaner":
        """Xóa cột rỗng hoàn toàn hoặc chỉ có một giá trị (xác định trên train,
        test xóa đúng các cột đó).

        Tham số
        -------
        keep : Cột luôn giữ lại dù thỏa điều kiện xóa (vd cột ID, cột target).
        """
        def fit(df):
            kept = schema.drop_useless_columns(df, exclude=keep).columns
            return [col for col in df.columns if col not in kept]

        def apply(df, to_drop):
            return df.drop(columns=[col for col in to_drop if col in df.columns])

        return self._add("Xóa cột vô dụng", "columns", apply, fit)

    # ------------------------------------------------------------- kiểu dữ liệu

    def fix_numbers(self, columns: ColumnsArg = None, vietnamese_format: bool = False) -> "Cleaner":
        """Chuyển cột chữ sang số: "1,200" -> 1200, "$5" -> 5, "(50)" -> -50, "15%" -> 15.

        Tham số
        -------
        columns : Cột cần chuyển. Bỏ trống = tự tìm cột chữ mà thực chất là số
            (tìm trên train; mã có số 0 ở đầu như "007" được giữ nguyên là chữ).
        vietnamese_format : True nếu số viết kiểu Việt Nam "1.234,5" (dấu chấm hàng nghìn,
            dấu phẩy thập phân).
        """
        options = {"thousands_sep": ".", "decimal_sep": ","} if vietnamese_format else {}

        def fit(df):
            return detect.detect_numeric_columns(df, **options) if columns is None else columns

        def apply(df, found):
            return schema.to_numeric(df, found, **options) if as_list(found) else df

        return self._add(f"Chuyển sang số{_describe_columns(columns)}", "types", apply, fit)

    def fix_booleans(self, columns: ColumnsArg = None) -> "Cleaner":
        """Chuyển cột có/không sang True/False ("yes"/"no", "có"/"không", "1"/"0", ...).

        Tham số
        -------
        columns : Cột cần chuyển. Bỏ trống = tự tìm (trên train).
        """
        def fit(df):
            return detect.detect_boolean_columns(df) if columns is None else columns

        def apply(df, found):
            return schema.to_boolean(df, found) if as_list(found) else df

        return self._add(f"Chuyển sang đúng/sai{_describe_columns(columns)}", "types", apply, fit)

    def fix_dates(
        self,
        columns: ColumnsArg = None,
        formats: Optional[Sequence[str]] = None,
        us_format: bool = False,
    ) -> "Cleaner":
        """Chuyển cột chữ sang ngày giờ. Giá trị không đọc được thành NaT.

        Tham số
        -------
        columns : Cột cần chuyển. Bỏ trống = tự tìm (trên train).
        formats : Định dạng ưu tiên thử trước, vd ["%d/%m/%Y"]. Bỏ trống = tự đoán.
        us_format : True nếu ngày viết kiểu Mỹ tháng/ngày/năm. Mặc định ngày/tháng/năm.
        """
        dayfirst = not us_format

        def fit(df):
            return detect.detect_date_columns(df, dayfirst=dayfirst) if columns is None else columns

        def apply(df, found):
            if not as_list(found):
                return df
            return parse_datetime(df, found, formats=formats, dayfirst=dayfirst)

        return self._add(f"Chuyển sang ngày giờ{_describe_columns(columns)}", "types", apply, fit)

    # ---------------------------------------------------------- giá trị & trùng

    def treat_as_missing(self, values: Union[Any, Sequence[Any]], columns: ColumnsArg = None) -> "Cleaner":
        """Coi các giá trị quy ước là "thiếu" (vd -999, 9999, "unknown") và đổi thành NaN.

        Chạy sau bước chuyển kiểu, nên ghi -999 dạng số là được.

        Tham số
        -------
        values : Một giá trị hoặc danh sách giá trị.
        columns : Cột / loại cột áp dụng. Bỏ trống = mọi cột.
        """
        original = list(values) if isinstance(values, (list, tuple, set)) else [values]
        # Khớp cả dạng chữ, phòng khi cột chưa được chuyển sang số.
        sentinels = original + [str(v) for v in original if not isinstance(v, str)]

        def fit(df):
            return list(df.columns) if columns is None else self._select(df, columns, ())

        def apply(df, selected):
            return missing.standardize_missing(df, selected, tokens=(), sentinel_values=sentinels)

        label = f"Coi {original} là thiếu{_describe_columns(columns)}"
        return self._add(label, "sentinels", apply, fit)

    def merge_variants(
        self, column: ColumnsArg, mapping: dict[str, list[str]], others: Any = None
    ) -> "Cleaner":
        """Gộp các cách viết khác nhau về một tên chuẩn. Không phân biệt hoa thường, dấu,
        khoảng trắng: "ha noi", "HÀ NỘI " đều khớp "Hà Nội".

        Tham số
        -------
        column : Cột (hoặc danh sách cột) cần gộp.
        mapping : {tên_chuẩn: [các biến thể]}, vd {"TP.HCM": ["HCM", "Sài Gòn"]}.
        others : Giá trị thay cho những gì không khớp mapping, vd "Khác".
            Bỏ trống = giữ nguyên.
        """
        unmatched = "keep" if others is None else "replace"

        def apply(df, _):
            return text.normalize_categories(df, column, mapping, unmatched=unmatched,
                                             replacement=others)

        return self._add(f"Gộp biến thể{_describe_columns(column)}", "categories", apply)

    def remove_duplicates(self, key: ColumnsArg = None, newest_by: Optional[str] = None) -> "Cleaner":
        """Xóa bản ghi trùng.

        Tham số
        -------
        key : Cột định danh bản ghi (vd "ma_kh"). Bỏ trống = chỉ xóa dòng giống hệt nhau.
            Có key: mỗi giá trị key giữ một dòng, ưu tiên dòng đầy đủ thông tin nhất.
        newest_by : Cột thời gian (vd "updated_at"). Có thì giữ dòng MỚI NHẤT của mỗi key.
        """
        if newest_by is not None and key is None:
            raise ValueError("newest_by cần đi kèm key.")

        def apply(df, _):
            if key is None:
                return duplicates.drop_exact_duplicates(df)
            strategy = "last" if newest_by else "most_complete"
            return duplicates.drop_key_duplicates(df, key, strategy=strategy, order_by=newest_by)

        label = "Xóa dòng trùng" + (f" theo {key}" if key else "")
        return self._add(label, "duplicates", apply)

    # ----------------------------------------------------------------- quy tắc

    def limit_values(
        self,
        column: str,
        min: Optional[Any] = None,  # noqa: A002 - tên ngắn gọn, dễ đọc khi gọi
        max: Optional[Any] = None,  # noqa: A002
        allowed: Optional[Sequence[Any]] = None,
        action: str = "missing",
    ) -> "Cleaner":
        """Giới hạn giá trị hợp lệ của một cột, vd tuổi 0-120, giá >= 0.

        Tham số
        -------
        column : Cột cần kiểm tra.
        min, max : Giá trị nhỏ nhất / lớn nhất hợp lệ (tính cả biên).
        allowed : Danh sách giá trị hợp lệ duy nhất, vd ["Nam", "Nữ"].
        action : Xử lý giá trị vi phạm: "missing" (đổi thành NaN), "clip" (kéo về min/max),
            "drop" (xóa dòng), "flag" (thêm cột cờ 0/1).
        """
        rule = {name: value for name, value in
                (("min", min), ("max", max), ("allowed", allowed)) if value is not None}
        if not rule:
            raise ValueError("Cần ít nhất một trong min, max, allowed.")
        base_action = _translate(action, ACTIONS)

        def apply(df, _):
            return outliers.enforce_value_rules(df, {column: rule}, action=base_action)

        return self._add(f"Giới hạn giá trị '{column}'", "rules", apply)

    def require(
        self,
        condition: Union[str, Callable[[pd.DataFrame], pd.Series]],
        name: Optional[str] = None,
        action: str = "flag",
    ) -> "Cleaner":
        """Yêu cầu một điều kiện giữa các cột phải đúng, vd "end_date >= start_date".

        Tham số
        -------
        condition : Điều kiện của dòng HỢP LỆ: chuỗi biểu thức hoặc hàm nhận DataFrame
            trả về True/False, vd lambda d: d.total == d.qty * d.price.
        name : Tên điều kiện (dùng đặt tên cột cờ). Bỏ trống = tự đặt.
        action : "flag" (thêm cột cờ violates_<name>), "drop" (xóa dòng vi phạm),
            "error" (báo lỗi nếu có dòng vi phạm).
        """
        rule_name = name or (condition if isinstance(condition, str) else f"rule_{len(self._steps)}")
        base_action = _translate(action, RULE_ACTIONS)

        def apply(df, _):
            return constraints.enforce_rules(df, {rule_name: condition}, action=base_action)

        return self._add(f"Kiểm tra điều kiện '{rule_name}'", "rules", apply)

    # ------------------------------------------------------- outlier & missing

    def handle_outliers(
        self, columns: ColumnsArg = None, action: str = "clip", method: str = "iqr"
    ) -> "Cleaner":
        """Xử lý outlier. Ngưỡng được tính trên train và dùng lại cho test.

        Tham số
        -------
        columns : Cột số cần xử lý. Bỏ trống = mọi cột "numeric" có hơn 2 giá trị khác nhau
            (không đụng tới cột ID).
        action : "clip" (kéo về ngưỡng), "missing" (đổi thành NaN), "drop" (xóa dòng),
            "flag" (thêm cột cờ 0/1).
        method : Cách tính ngưỡng: "iqr" (mặc định, hợp đa số trường hợp), "zscore",
            "mad", "percentile". Xem compute_outlier_bounds trong README.
        """
        base_action = _translate(action, ACTIONS)

        def fit(df):
            selected = self._select(df, columns, ("numeric",))
            if columns is None:
                selected = [col for col in selected if df[col].nunique() > 2]
            return {col: outliers.compute_outlier_bounds(df[col], method) for col in selected}

        def apply(df, bounds):
            if not bounds:
                return df
            return outliers.handle_outliers(df, list(bounds), bounds=bounds, action=base_action)

        return self._add(f"Xử lý outlier{_describe_columns(columns)}", "outliers", apply, fit)

    def add_missing_flags(self, columns: ColumnsArg = None) -> "Cleaner":
        """Thêm cột cờ <tên>_was_missing (0/1) cho các cột có ô thiếu TRONG TRAIN.
        Test luôn có đúng các cột cờ đó, kể cả khi test không thiếu gì.

        Tham số
        -------
        columns : Cột / loại cột cần xét. Bỏ trống = mọi cột trừ "id" và "text".
        """
        def fit(df):
            selected = self._select(df, columns, ("numeric", "categorical", "boolean", "temporal"))
            return [col for col in selected if df[col].isna().any()]

        def apply(df, flagged):
            if not flagged:
                return df
            return missing.add_missing_flags(df, flagged, only_if_has_missing=False)

        return self._add(f"Thêm cột cờ missing{_describe_columns(columns)}", "flags", apply, fit)

    def fill_missing(
        self,
        columns: ColumnsArg = None,
        how: str = "auto",
        by: ColumnsArg = None,
        value: Any = None,
    ) -> "Cleaner":
        """Điền ô thiếu. Giá trị điền được tính trên train và dùng lại cho test.

        Tham số
        -------
        columns : Cột / loại cột cần điền, vd "gia", "numeric", ["categorical", "gia"].
            Bỏ trống = mọi cột "numeric", "categorical", "boolean"
            (không điền cột ID, văn bản tự do và ngày giờ).
        how : "auto": cột số dùng median, cột category / boolean dùng giá trị xuất hiện
            nhiều nhất. Hoặc chỉ định "median", "mean", "mode".
        by : Tính giá trị điền riêng theo nhóm, vd by="category". Nhóm không có dữ liệu
            sẽ dùng giá trị chung của cả bảng.
        value : Điền bằng một giá trị cố định, vd 0 hoặc "Unknown" (khi đó bỏ qua how/by).
        """
        if how not in FILL_METHODS:
            raise ValueError(f"how phải là một trong {FILL_METHODS}")
        groups = as_list(by)

        def fit(df):
            selected = self._select(df, columns, ("numeric", "categorical", "boolean"))
            selected = [col for col in selected if col not in groups]
            strategies = {}
            if value is None:
                types = column_types.column_types(df[selected], self._type_overrides)
                for type_name, cols in types.items():
                    for col in cols:
                        strategies[col] = how if how != "auto" else _auto_strategy(col, type_name)
            return {"strategies": strategies, "columns": selected,
                    "reference": df[selected + groups].copy()}

        def apply(df, learned):
            if value is not None:
                return missing.fill_missing(df, learned["columns"], strategy="constant",
                                            fill_value=value)
            for col, strategy in learned["strategies"].items():
                df = missing.fill_missing(df, col, strategy=strategy, group_by=groups or None,
                                          reference=learned["reference"])
            return df

        label = f"Điền missing{_describe_columns(columns)}" + (f" bằng {value!r}" if value is not None else "")
        return self._add(label, "fill", apply, fit)

    def fill_forward(
        self, columns: ColumnsArg = None, order_by: ColumnsArg = None, by: ColumnsArg = None
    ) -> "Cleaner":
        """Điền ô thiếu bằng giá trị gần nhất phía trước (dữ liệu theo thời gian).

        Tham số
        -------
        columns : Cột / loại cột cần điền. Bỏ trống = mọi cột trừ "id" và "text".
        order_by : Cột thời gian để sắp thứ tự trước khi điền. Thứ tự dòng không đổi.
        by : Điền riêng trong từng nhóm, vd từng cửa hàng / cảm biến.
        """
        skipped = as_list(by) + as_list(order_by)

        def fit(df):
            default = ("numeric", "categorical", "boolean", "temporal")
            return [col for col in self._select(df, columns, default) if col not in skipped]

        def apply(df, selected):
            return missing.fill_missing(df, selected, strategy="ffill", group_by=by, sort_by=order_by)

        return self._add(f"Điền theo giá trị trước{_describe_columns(columns)}", "fill", apply, fit)

    # ---------------------------------------------------------------- mở rộng

    def pipe(self, func: Callable[..., pd.DataFrame], *args, label: Optional[str] = None,
             **kwargs) -> "Cleaner":
        """Thêm bước tự viết: bất kỳ hàm nào nhận DataFrame và trả về DataFrame.

        Bước này chạy ngay sau bước được thêm trước nó.

        Tham số
        -------
        func : Hàm cần chạy, vd một hàm của data_processing hoặc hàm tự viết.
        *args, **kwargs : Tham số truyền thêm cho func.
        label : Tên hiển thị trong báo cáo. Bỏ trống = tên hàm.
        """
        stage = self._steps[-1].stage if self._steps else 0
        step = _Step(label or getattr(func, "__name__", "bước tự viết"), stage,
                     lambda df, _: func(df, *args, **kwargs))
        self._steps.append(step)
        self._fitted = False
        return self

    # ---------------------------------------------------------------- nội bộ

    def _select(self, df: pd.DataFrame, columns: ColumnsArg, default_types: tuple) -> list[str]:
        return column_types.select_columns(df, columns, default_types, self._type_overrides)

    def _add(self, label: str, stage: str, apply, fit=None) -> "Cleaner":
        self._steps.append(_Step(label, STAGES[stage], apply, fit))
        self._fitted = False
        return self

    def _ordered_steps(self) -> list[_Step]:
        return sorted(self._steps, key=lambda step: step.stage)  # sorted giữ thứ tự khi cùng stage

    def _run(self, df: pd.DataFrame, learn: bool) -> pd.DataFrame:
        # Khi có báo cáo thì tắt log kỹ thuật của các hàm lẻ để không bị lặp thông tin.
        quiet = _silenced(logger) if self._track_changes else nullcontext()
        with quiet:
            return self._run_steps(df, learn)

    def _run_steps(self, df: pd.DataFrame, learn: bool) -> pd.DataFrame:
        current = df
        records = []
        for step in self._ordered_steps():
            if learn:
                step.state = step.fit(current) if step.fit else None
            result = step.apply(current, step.state)
            if self._track_changes:
                records.append(StepChange(step.label, describe_changes(current, result)))
            current = result

        if learn:
            self._fitted = True
        if self._track_changes:
            types = column_types.column_types(current, self._type_overrides)
            self._report = Report(df.shape, current.shape, records, types)
        return current


@contextmanager
def _silenced(target: logging.Logger) -> Iterator[None]:
    previous_level = target.level
    target.setLevel(logging.ERROR)
    try:
        yield
    finally:
        target.setLevel(previous_level)


def _auto_strategy(col: str, type_name: str) -> str:
    if type_name == "numeric":
        return "median"
    if type_name in ("categorical", "boolean"):
        return "mode"
    raise ValueError(
        f"Cột {col!r} là loại {type_name!r}, không tự điền được. "
        f"Hãy dùng fill_missing({col!r}, value=...)"
        + (" hoặc fill_forward(...)" if type_name == "temporal" else "")
        + f", hoặc sửa loại bằng set_types(...)."
    )


def _translate(action: str, allowed: dict[str, str]) -> str:
    if action not in allowed:
        raise ValueError(f"action phải là một trong {tuple(allowed)}")
    return allowed[action]


def _describe_columns(columns: ColumnsArg) -> str:
    if columns is None:
        return ""
    return f" ({', '.join(as_list(columns))})"
