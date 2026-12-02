"""Feature selection: correlation matrix, duplicate removal, and top-k% Feature Importance."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pdt


class FeatureSelectionError(ValueError):
    """Raised when feature selection inputs or configuration are invalid."""


def _is_numeric_col(series: pd.Series) -> bool:
    return (
        pdt.is_numeric_dtype(series)
        and not pdt.is_bool_dtype(series)
        and not pdt.is_complex_dtype(series)
    )


def _infer_task(y: pd.Series) -> str:
    if pdt.is_bool_dtype(y) or pdt.is_object_dtype(y) or pdt.is_string_dtype(y) or isinstance(y.dtype, pd.CategoricalDtype):
        return "classification"
    if pdt.is_integer_dtype(y) and y.nunique(dropna=True) <= 20:
        return "classification"
    return "regression"


def _encode_features(x: pd.DataFrame) -> pd.DataFrame:
    """Prepare numeric matrix for tree-based feature importance without modifying original df."""
    out = pd.DataFrame(index=x.index)
    for col in x.columns:
        s = x[col]
        if pdt.is_bool_dtype(s):
            out[col] = s.astype("int8")
        elif _is_numeric_col(s):
            cleaned = s.replace([np.inf, -np.inf], np.nan)
            med = cleaned.median()
            out[col] = cleaned.fillna(0.0 if pd.isna(med) else med).astype("float64")
        elif pdt.is_datetime64_any_dtype(s):
            ns = s.astype("int64")
            out[col] = ns.where(s.notna(), 0).astype("float64")
        else:
            out[col] = pd.Categorical(s).codes.astype("float64")
    return out


def select_features(
    df: pd.DataFrame,
    target_col: str,
    *,
    feature_cols: Sequence[str] | None = None,
    exclude_cols: Sequence[str] = (),
    corr_threshold: float = 0.90,
    corr_method: str = "pearson",
    top_fraction: float = 0.20,
    min_features: int = 1,
    task: str = "auto",
    n_estimators: int = 100,
    random_state: int = 42,
    drop_constant: bool = True,
) -> dict[str, Any]:
    """Tính ma trận tương quan, loại bỏ biến trùng lặp/tương quan cao và cắt lấy Top Feature Importance.

    Quy trình 3 bước:
      1. Loại bỏ biến hằng số (tuỳ chọn) và các biến trùng lặp hoàn toàn (giá trị giống hệt cột khác).
      2. Tính ma trận tương quan (`corr_method`) giữa các biến số và loại bỏ các biến có
         ``|corr| >= corr_threshold`` (khi 2 biến tương quan cao, ưu tiên giữ biến có tương quan
         mạnh hơn với `target_col`).
      3. Huấn luyện mô hình cây (RandomForest) để đo Feature Importance và cắt lấy
         ``top_fraction`` (ví dụ 0.10–0.20 tương ứng Top 10%–20%) biến quan trọng nhất.

    Parameters
    ----------
    df:
        DataFrame đầu vào (không bị sửa đổi).
    target_col:
        Tên cột mục tiêu.
    feature_cols:
        Danh sách cột đầu vào. ``None`` = lấy tất cả cột trừ ``target_col`` và ``exclude_cols``.
    exclude_cols:
        Danh sách cột cần bỏ qua (ID, ngày tháng, cột rò rỉ target...).
    corr_threshold:
        Ngưỡng tương quan tuyệt đối trong ``(0, 1]`` để loại bỏ biến đa cộng tuyến (mặc định ``0.90``).
    corr_method:
        Phương pháp tính tương quan: ``"pearson"`` (mặc định), ``"spearman"``, hoặc ``"kendall"``.
    top_fraction:
        Tỷ lệ biến giữ lại theo Feature Importance trong ``(0, 1]`` (mặc định ``0.20`` = Top 20%).
    min_features:
        Số lượng biến tối thiểu giữ lại sau khi cắt top (mặc định ``1``).
    task:
        ``"auto"`` (tự suy từ `target_col`), ``"classification"``, hoặc ``"regression"``.
    n_estimators:
        Số cây của RandomForest để ước lượng Feature Importance (mặc định ``100``).
    random_state:
        Seed cố định để tái lập kết quả (mặc định ``42``).
    drop_constant:
        True (mặc định): tự động loại biến hằng số (chỉ có <= 1 giá trị duy nhất).

    Returns
    -------
    dict[str, Any]
        - ``selected_features``: ``list[str]`` — Top biến được chọn.
        - ``corr_matrix``: ``pd.DataFrame`` — Ma trận tương quan giữa các biến số.
        - ``importance_table``: ``pd.DataFrame`` — Bảng ``[feature, importance, rank, cumulative_importance, selected]``.
        - ``dropped_constant``: ``list[str]`` — Biến hằng số bị loại.
        - ``dropped_duplicates``: ``pd.DataFrame`` — Biến trùng lặp hoàn toàn ``[feature, duplicate_of]``.
        - ``dropped_correlated``: ``pd.DataFrame`` — Biến tương quan cao bị loại ``[feature, correlated_with, correlation]``.
        - ``summary``: ``dict[str, Any]`` — Thống kê số lượng biến qua từng bước.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise FeatureSelectionError("df phải là pandas DataFrame không rỗng.")
    if df.columns.has_duplicates:
        raise FeatureSelectionError("df có tên cột bị trùng; cần đổi tên trước khi chạy.")
    if target_col not in df.columns:
        raise FeatureSelectionError(f"Thiếu cột target_col {target_col!r} trong df.")
    if corr_method not in ("pearson", "spearman", "kendall"):
        raise FeatureSelectionError(f"corr_method phải là 'pearson', 'spearman' hoặc 'kendall', nhận {corr_method!r}.")
    if isinstance(corr_threshold, bool) or not (0 < float(corr_threshold) <= 1.0):
        raise FeatureSelectionError(f"corr_threshold phải nằm trong (0, 1], nhận {corr_threshold!r}.")
    if isinstance(top_fraction, bool) or not (0 < float(top_fraction) <= 1.0):
        raise FeatureSelectionError(f"top_fraction phải nằm trong (0, 1], nhận {top_fraction!r}.")
    if isinstance(min_features, bool) or not isinstance(min_features, int) or min_features < 1:
        raise FeatureSelectionError(f"min_features phải là số nguyên >= 1, nhận {min_features!r}.")
    if task not in ("auto", "classification", "regression"):
        raise FeatureSelectionError(f"task phải là 'auto', 'classification' hoặc 'regression', nhận {task!r}.")
    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
        raise FeatureSelectionError(f"n_estimators phải là số nguyên >= 1, nhận {n_estimators!r}.")

    skip = {target_col, *exclude_cols}
    if feature_cols is None:
        candidates = [c for c in df.columns if c not in skip]
    else:
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise FeatureSelectionError(f"Các cột feature_cols không tồn tại trong df: {missing}")
        candidates = [c for c in feature_cols if c != target_col]

    if not candidates:
        raise FeatureSelectionError("Không có biến đầu vào nào để lựa chọn.")

    valid_mask = df[target_col].notna()
    if not valid_mask.any():
        raise FeatureSelectionError(f"Cột target_col {target_col!r} toàn giá trị thiếu.")

    work_df = df.loc[valid_mask].reset_index(drop=True)
    y_series = work_df[target_col]
    resolved_task = _infer_task(y_series) if task == "auto" else task
    if resolved_task == "classification" and y_series.nunique() < 2:
        raise FeatureSelectionError(f"Bài toán classification cần ít nhất 2 lớp ở cột {target_col!r}.")

    n_initial = len(candidates)

    # Bước 1a: Loại biến hằng số
    dropped_constant: list[str] = []
    if drop_constant:
        kept_after_const: list[str] = []
        for col in candidates:
            if work_df[col].nunique(dropna=True) <= 1:
                dropped_constant.append(col)
            else:
                kept_after_const.append(col)
        candidates = kept_after_const

    # Bước 1b: Loại biến trùng lặp hoàn toàn (giá trị giống hệt nhau trên mọi dòng)
    dup_rows: list[dict[str, str]] = []
    kept_after_dup: list[str] = []
    seen_hashes: dict[int, list[str]] = {}
    for col in candidates:
        col_series = work_df[col]
        col_hash = int(pd.util.hash_pandas_object(col_series, index=False).sum())
        duplicate_of: str | None = None
        for prev_col in seen_hashes.get(col_hash, []):
            if col_series.equals(work_df[prev_col]):
                duplicate_of = prev_col
                break
        if duplicate_of is not None:
            dup_rows.append({"feature": col, "duplicate_of": duplicate_of})
        else:
            seen_hashes.setdefault(col_hash, []).append(col)
            kept_after_dup.append(col)

    dropped_duplicates = pd.DataFrame(dup_rows, columns=["feature", "duplicate_of"])
    candidates = kept_after_dup

    if not candidates:
        raise FeatureSelectionError("Tất cả biến đều bị loại ở bước lọc hằng số / trùng lặp.")

    # Bước 2: Tính ma trận tương quan trên các biến số & loại biến tương quan cao (|corr| >= corr_threshold)
    numeric_cols = [c for c in candidates if _is_numeric_col(work_df[c])]
    corr_rows: list[dict[str, Any]] = []

    if numeric_cols:
        num_frame = work_df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        corr_matrix = num_frame.corr(method=corr_method)

        # Độ tương quan với target để ưu tiên giữ biến liên quan mạnh hơn với target
        if _is_numeric_col(y_series) or pdt.is_bool_dtype(y_series):
            y_num = y_series.astype("float64")
            target_corr = num_frame.apply(lambda s: abs(s.corr(y_num, method=corr_method))).fillna(0.0).to_dict()
        else:
            target_corr = {c: 0.0 for c in numeric_cols}

        dropped_corr_set: set[str] = set()
        for i, col_i in enumerate(numeric_cols):
            if col_i in dropped_corr_set:
                continue
            for col_j in numeric_cols[i + 1 :]:
                if col_j in dropped_corr_set:
                    continue
                val = corr_matrix.at[col_i, col_j]
                if pd.notna(val) and abs(float(val)) >= corr_threshold:
                    # Giữ biến có tương quan mạnh hơn với target (hòa thì giữ biến xuất hiện trước)
                    if target_corr.get(col_j, 0.0) > target_corr.get(col_i, 0.0):
                        to_drop, to_keep = col_i, col_j
                    else:
                        to_drop, to_keep = col_j, col_i
                    dropped_corr_set.add(to_drop)
                    corr_rows.append(
                        {
                            "feature": to_drop,
                            "correlated_with": to_keep,
                            "correlation": float(val),
                        }
                    )
                    if to_drop == col_i:
                        break

        candidates = [c for c in candidates if c not in dropped_corr_set]
    else:
        corr_matrix = pd.DataFrame()

    dropped_correlated = pd.DataFrame(corr_rows, columns=["feature", "correlated_with", "correlation"])

    if not candidates:
        raise FeatureSelectionError("Không còn biến nào sau bước lọc tương quan.")

    # Bước 3: Tính Feature Importance và cắt lấy Top top_fraction (10%-20%)
    try:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    except ImportError as exc:  # pragma: no cover
        raise FeatureSelectionError("scikit-learn là bắt buộc: pip install scikit-learn") from exc

    x_encoded = _encode_features(work_df[candidates])
    if resolved_task == "classification":
        y_enc = pd.Categorical(y_series).codes if not _is_numeric_col(y_series) else y_series.to_numpy()
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        model.fit(x_encoded, y_enc)
    else:
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        model.fit(x_encoded, y_series.to_numpy(dtype="float64"))

    importances = np.asarray(model.feature_importances_, dtype="float64")
    importance_table = (
        pd.DataFrame({"feature": candidates, "importance": importances})
        .sort_values("importance", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    importance_table["rank"] = np.arange(1, len(importance_table) + 1)
    importance_table["cumulative_importance"] = importance_table["importance"].cumsum()

    k = min(len(importance_table), max(min_features, math.ceil(top_fraction * len(importance_table))))
    importance_table["selected"] = False
    importance_table.loc[: k - 1, "selected"] = True
    selected_features = importance_table.loc[importance_table["selected"], "feature"].tolist()

    summary = {
        "task": resolved_task,
        "n_initial": n_initial,
        "n_dropped_constant": len(dropped_constant),
        "n_dropped_duplicates": len(dropped_duplicates),
        "n_dropped_correlated": len(dropped_correlated),
        "n_after_dedup_corr": len(candidates),
        "n_selected": len(selected_features),
        "top_fraction": float(top_fraction),
        "corr_threshold": float(corr_threshold),
    }

    return {
        "selected_features": selected_features,
        "corr_matrix": corr_matrix,
        "importance_table": importance_table,
        "dropped_constant": dropped_constant,
        "dropped_duplicates": dropped_duplicates,
        "dropped_correlated": dropped_correlated,
        "summary": summary,
    }
