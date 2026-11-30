"""Tự nhận diện cột chữ mà thực chất là số hoặc ngày giờ."""

from __future__ import annotations

import pandas as pd

from ._utils import TEXT_DTYPES, resolve_columns
from .schema import _numeric_parse_options, _parse_numeric_series

# Mã có số 0 ở đầu (vd mã bưu chính "01234", mã KH "007") không được đổi sang số,
# vì sẽ mất số 0.
LEADING_ZERO_CODE = r"^0\d"
# Chỉ thử trên tối đa chừng này giá trị để dò nhanh trên dữ liệu lớn.
DEFAULT_SAMPLE_SIZE = 1000


def detect_numeric_columns(
    df: pd.DataFrame,
    min_success_ratio: float = 0.95,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    **parse_options,
) -> list[str]:
    """Tìm cột chữ mà thực chất là số.

    Tham số
    -------
    df : DataFrame cần dò.
    min_success_ratio : Tỉ lệ tối thiểu (trong số ô không rỗng) phải đọc được thành số.
    sample_size : Chỉ thử trên tối đa chừng này giá trị không rỗng (rải đều trong cột).
    **parse_options : Cách đọc số, như `to_numeric` (thousands_sep, decimal_sep, ...).
    """
    options = _numeric_parse_options(parse_options)
    found = []
    for col in resolve_columns(df, None, dtype_include=TEXT_DTYPES):
        values = _spread_sample(df[col].dropna(), sample_size)
        if values.empty or values.astype(str).str.strip().str.match(LEADING_ZERO_CODE).any():
            continue
        if _parse_numeric_series(values, **options).notna().mean() >= min_success_ratio:
            found.append(col)
    return found


# Cột ngày thực tế cần có dấu hiệu định dạng ngày/giờ (dấu phân cách hoặc tên tháng)
# để không nhận nhầm cột năm / số nguyên 4 chữ số bị bẩn (vd "2020") hay số thập phân ("2024.5").
DATE_SHAPE_PATTERN = r"[-/:\s]|[A-Za-z]|\..*\."


def detect_date_columns(
    df: pd.DataFrame,
    dayfirst: bool = True,
    min_success_ratio: float = 0.8,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> list[str]:
    """Tìm cột chữ mà thực chất là ngày giờ.

    Tham số
    -------
    df : DataFrame cần dò.
    dayfirst : Coi số đầu tiên là ngày (dd/mm/yyyy). False cho kiểu Mỹ (mm/dd/yyyy).
    min_success_ratio : Tỉ lệ tối thiểu (trong số ô không rỗng) phải đọc được thành ngày.
    sample_size : Chỉ thử trên tối đa chừng này giá trị (rải đều trong cột) để chạy nhanh.
    """
    found = []
    for col in resolve_columns(df, None, dtype_include=TEXT_DTYPES):
        sample = _spread_sample(df[col].dropna(), sample_size).astype(str).str.strip()
        if sample.empty:
            continue
        has_date_shape = sample.str.contains(DATE_SHAPE_PATTERN, regex=True)
        if (sample.str.contains(r"\d") & has_date_shape).mean() < min_success_ratio:
            continue
        try:
            parsed = pd.to_datetime(sample, format="mixed", dayfirst=dayfirst, errors="coerce")
        except (ValueError, TypeError):
            continue
        if parsed.where(has_date_shape).notna().mean() >= min_success_ratio:
            found.append(col)
    return found


def _spread_sample(values: pd.Series, size: int) -> pd.Series:
    """Lấy mẫu rải đều cả cột (không chỉ đầu cột), cố định để kết quả lặp lại được."""
    if len(values) <= size:
        return values
    step = len(values) / size
    return values.iloc[[int(i * step) for i in range(size)]]
