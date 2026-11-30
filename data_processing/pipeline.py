"""Preprocessor: dựng pipeline tiền xử lý từ config (dict / YAML), lưu và nạp lại được."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional, Union

import joblib
from sklearn.pipeline import Pipeline

from .base import BaseTransformer, align_to_schema, _as_frame
from .cleaners import CategoryMerger, ColumnNameCleaner, TextCleaner, TypeCaster
from .encoders import CategoryEncoder
from .imputers import MissingImputer
from .outliers import OutlierClipper
from .scalers import NumericScaler

# Các bước theo ĐÚNG thứ tự chạy. Thứ tự trong config không ảnh hưởng.
STEPS = {
    "clean_names": ColumnNameCleaner,
    "clean_text": TextCleaner,
    "cast_types": TypeCaster,
    "merge_categories": CategoryMerger,
    "impute": MissingImputer,
    "outliers": OutlierClipper,
    "encode": CategoryEncoder,
    "scale": NumericScaler,
}
# Bộ mặc định an toàn: chỉ làm những gì mọi mô hình đều cần. Outlier và scale tùy bài toán
# nên mặc định tắt.
DEFAULT_CONFIG = {
    "clean_names": True,
    "clean_text": True,
    "cast_types": True,
    "merge_categories": False,
    "impute": True,
    "outliers": False,
    "encode": True,
    "scale": False,
}
# Bước nhận tham số `exclude` (cột không bao giờ bị đụng tới, vd ID).
STEPS_WITH_EXCLUDE = {"clean_text", "cast_types", "impute", "outliers", "encode", "scale"}

Config = dict[str, Any]


class Preprocessor(BaseTransformer):
    """Pipeline tiền xử lý dựng từ config.

    Ví dụ config (mọi khóa đều tùy chọn; khóa nào không ghi thì dùng DEFAULT_CONFIG):

        {
            "exclude": ["ma_kh"],                          # cột không bao giờ bị đụng tới
            "cast_types": {"vietnamese_numbers": True},
            "merge_categories": {"mapping": {"thanh_pho": {"Hà Nội": ["HN"]}}},
            "impute": {"numeric": "median", "add_indicator": True},
            "outliers": {"method": "iqr"},
            "encode": {"method": "onehot", "max_categories": 20},
            "scale": {"method": "robust"},
        }

    Giá trị của mỗi bước: True (bật với tham số mặc định), False (tắt), hoặc dict tham số
    của transformer tương ứng (xem STEPS). Tên cột trong config là tên SAU bước clean_names.

    Tham số
    -------
    config : dict như trên. Bỏ trống = DEFAULT_CONFIG.
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config

    # ----------------------------------------------------------- tạo / lưu / nạp

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Preprocessor":
        """Tạo Preprocessor từ file YAML có cùng cấu trúc với config dict."""
        import yaml

        with open(path, encoding="utf-8") as handle:
            return cls(yaml.safe_load(handle) or {})

    def save(self, path: Union[str, Path]) -> Path:
        """Lưu toàn bộ trạng thái đã fit (median, ngưỡng, bảng mã hóa, ...) vào một file."""
        path = Path(path)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Preprocessor":
        """Nạp Preprocessor đã lưu bằng save()."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"File {path} không chứa Preprocessor mà là {type(obj).__name__}.")
        return obj

    # ------------------------------------------------------------------ chạy

    def fit_transform(self, X, y=None, **fit_params):
        # Gọi fit_transform của Pipeline để các bước như target encoding dùng cross-fitting.
        X = _as_frame(X)
        self._record_schema(X)
        self.pipeline_ = build_pipeline(self.config)
        result = self.pipeline_.fit_transform(X, y)
        self.feature_names_out_ = list(result.columns)
        return result

    def _fit(self, X, y):
        self.pipeline_ = build_pipeline(self.config).fit(X, y)

    def _transform(self, X):
        return self.pipeline_.transform(X)

    def transform(self, X):
        # Kiểm tra schema ở đầu vào; từng bước bên trong cũng tự kiểm tra lại.
        X = align_to_schema(_as_frame(X), self.input_schema_, type(self).__name__)
        return self._transform(X)


def build_pipeline(config: Optional[Config] = None) -> Pipeline:
    """Dựng sklearn Pipeline từ config (xem Preprocessor)."""
    merged = resolve_config(config)
    exclude = merged.pop("exclude", None)
    steps = []
    for name, step_class in STEPS.items():
        setting = merged[name]
        if setting is False or setting is None:
            continue
        params = {} if setting is True else dict(setting)
        if exclude and name in STEPS_WITH_EXCLUDE:
            params.setdefault("exclude", exclude)
        try:
            steps.append((name, step_class(**params)))
        except TypeError as error:
            raise ValueError(f"Bước {name!r} có tham số không hợp lệ: {error}") from error
    if not steps:
        raise ValueError("Config đã tắt hết các bước.")
    return Pipeline(steps)


def resolve_config(config: Optional[Config]) -> Config:
    """Gộp config người dùng vào DEFAULT_CONFIG và kiểm tra khóa hợp lệ."""
    user = copy.deepcopy(config or {})
    unknown = set(user) - set(STEPS) - {"exclude"}
    if unknown:
        raise ValueError(f"Config có khóa không hợp lệ: {sorted(unknown)}; "
                         f"khóa hợp lệ: {['exclude', *STEPS]}")
    return {**DEFAULT_CONFIG, **user}
