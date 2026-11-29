"""Báo cáo dễ đọc về những gì mỗi bước làm sạch đã thay đổi."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


@dataclass
class StepChange:
    """Thay đổi của một bước: tên bước và danh sách mô tả thay đổi."""

    step: str
    changes: list[str] = field(default_factory=list)


class Report:
    """Kết quả của một lần chạy Cleaner. In ra (print) để xem."""

    def __init__(self, shape_before: tuple[int, int], shape_after: tuple[int, int],
                 steps: list[StepChange], column_types: Optional[dict[str, list[str]]] = None):
        self.shape_before = shape_before
        self.shape_after = shape_after
        self.steps = steps
        self.column_types = column_types or {}

    def __str__(self) -> str:
        (rows_before, cols_before), (rows_after, cols_after) = self.shape_before, self.shape_after
        lines = [
            f"BÁO CÁO LÀM SẠCH: {rows_before} dòng x {cols_before} cột"
            f" -> {rows_after} dòng x {cols_after} cột"
        ]
        for number, step in enumerate(self.steps, start=1):
            if not step.changes:
                lines.append(f"{number:>2}. {step.step}: không thay đổi")
                continue
            lines.append(f"{number:>2}. {step.step}")
            lines.extend(f"      - {change}" for change in step.changes)

        non_empty = {name: cols for name, cols in self.column_types.items() if cols}
        if non_empty:
            lines.append("LOẠI CỘT (sửa bằng set_types nếu sai):")
            lines.extend(f"      - {name}: {', '.join(map(str, cols))}" for name, cols in non_empty.items())
        return "\n".join(lines)

    __repr__ = __str__

    def to_frame(self) -> pd.DataFrame:
        """Báo cáo dạng bảng: mỗi dòng là một thay đổi."""
        rows = [
            {"step_number": number, "step": step.step, "change": change}
            for number, step in enumerate(self.steps, start=1)
            for change in (step.changes or ["không thay đổi"])
        ]
        return pd.DataFrame(rows, columns=["step_number", "step", "change"])


def describe_changes(before: pd.DataFrame, after: pd.DataFrame) -> list[str]:
    """So sánh hai DataFrame và mô tả khác biệt bằng câu ngắn gọn."""
    changes: list[str] = []

    renamed = _detect_renamed_columns(before, after)
    if renamed:
        pairs = ", ".join(f"'{old}' -> '{new}'" for old, new in renamed.items())
        changes.append(f"đổi tên {len(renamed)} cột: {pairs}")
        after = after.rename(columns={new: old for old, new in renamed.items()})

    removed_columns = [col for col in before.columns if col not in after.columns]
    added_columns = [col for col in after.columns if col not in before.columns]
    if removed_columns:
        changes.append(f"xóa cột: {', '.join(map(str, removed_columns))}")
    if added_columns:
        changes.append(f"thêm cột: {', '.join(map(str, added_columns))}")

    row_difference = len(after) - len(before)
    if row_difference < 0:
        changes.append(f"xóa {-row_difference} dòng")
    elif row_difference > 0:
        changes.append(f"thêm {row_difference} dòng")

    if _rows_are_comparable(before, after):
        common_rows = after.index
        for col in [c for c in before.columns if c in after.columns]:
            summary = _describe_column(col, before.loc[common_rows, col], after[col])
            if summary:
                changes.append(summary)
    return changes


def _detect_renamed_columns(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    """Cột đổi tên = cùng vị trí, khác tên, dữ liệu giống hệt."""
    if before.shape != after.shape:
        return {}
    renamed = {}
    for position, (old, new) in enumerate(zip(before.columns, after.columns)):
        if old != new and before.iloc[:, position].equals(after.iloc[:, position]):
            renamed[old] = new
    return renamed


def _rows_are_comparable(before: pd.DataFrame, after: pd.DataFrame) -> bool:
    return (
        before.index.is_unique
        and after.index.is_unique
        and bool(after.index.isin(before.index).all())
    )


def _describe_column(col: str, before: pd.Series, after: pd.Series) -> Optional[str]:
    parts = []
    same_dtype = before.dtype == after.dtype
    if not same_dtype:
        parts.append(f"kiểu {before.dtype} -> {after.dtype}")

    was_missing, is_missing = before.isna(), after.isna()
    became_missing = int((~was_missing & is_missing).sum())
    filled = int((was_missing & ~is_missing).sum())
    if became_missing:
        parts.append(f"{became_missing} ô thành rỗng")
    if filled:
        parts.append(f"điền {filled} ô")

    if same_dtype:
        both_present = ~was_missing & ~is_missing
        modified = _count_different(before[both_present], after[both_present])
        if modified:
            parts.append(f"sửa {modified} ô")

    return f"'{col}': " + ", ".join(parts) if parts else None


def _count_different(before: pd.Series, after: pd.Series) -> int:
    try:
        return int((before != after).sum())
    except TypeError:
        return int((before.astype(object) != after.astype(object)).sum())
