"""Làm sạch tự động, không cần tham số cho trường hợp phổ biến."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from .cleaner import Cleaner
from .schema import _to_snake_case


def auto_cleaner(key: Optional[str] = None) -> Cleaner:
    """Cleaner dựng sẵn các bước sửa những lỗi CHẮC CHẮN là lỗi:

    1. Chuẩn hóa tên cột (snake_case, bỏ dấu)
    2. Làm sạch chữ, đổi "N/A" / "null" / "-" / "" ... thành NaN
    3. Xóa cột rỗng hoàn toàn hoặc chỉ có một giá trị
    4. Tự nhận diện và chuyển cột số, cột đúng/sai, cột ngày giờ đang lưu dạng chữ
    5. Xóa dòng trùng

    Không tự xử lý outlier hay điền missing vì đó là quyết định tùy bài toán.
    Muốn thêm thì nối tiếp, thứ tự chạy sẽ tự đúng:
        dp.auto_cleaner(key="id").handle_outliers().fill_missing()

    Tham số
    -------
    key : Cột định danh bản ghi (vd mã khách hàng), có thể ghi tên gốc hoặc tên đã chuẩn hóa.
        Có key thì mỗi key giữ một dòng (dòng đầy đủ nhất), cột key không bao giờ bị xóa,
        và được coi là loại "id" (không bị điền missing hay xử lý outlier).
        Bỏ trống thì chỉ xóa dòng giống hệt nhau.
    """
    key_name = _to_snake_case(key, remove_accents=True) if key is not None else None
    cleaner = Cleaner()
    if key_name is not None:
        cleaner.set_types(id=key_name)
    return (
        cleaner
        .standardize_names()
        .clean_text()
        .drop_useless_columns(keep=key_name)
        .fix_numbers()
        .fix_booleans()
        .fix_dates()
        .remove_duplicates(key=key_name)
    )


def auto_clean(df: pd.DataFrame, key: Optional[str] = None, show_report: bool = True) -> pd.DataFrame:
    """Làm sạch tự động trong một dòng. Xem các bước ở `auto_cleaner`.

    Tham số
    -------
    df : Dữ liệu thô.
    key : Cột định danh bản ghi (tùy chọn), xem `auto_cleaner`.
    show_report : In báo cáo những gì đã thay đổi.
    """
    cleaner = auto_cleaner(key)
    result = cleaner.fit_transform(df)
    if show_report:
        print(cleaner.report())
    return result
