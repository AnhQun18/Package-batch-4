"""data_processing: tiền xử lý dữ liệu dạng bảng cho cả nhóm, bọc quanh scikit-learn.

Dùng nhanh:
    pre = dp.Preprocessor(config)          # config: dict hoặc Preprocessor.from_yaml(...)
    X_train = pre.fit_transform(train)     # học trên train
    X_test = pre.transform(test)           # áp dụng y nguyên cho test / dữ liệu thật
    pre.save("preprocessor.joblib")        # lưu cho bước Modelling / Inference

Từng transformer (kế thừa sklearn, luôn trả về DataFrame) cũng dùng riêng được,
hoặc cắm thẳng vào sklearn.pipeline.Pipeline.
"""

from .base import BaseTransformer, SchemaError, SchemaWarning
from .cleaners import CategoryMerger, ColumnNameCleaner, TextCleaner, TypeCaster
from .column_types import column_types
from .detect import detect_date_columns, detect_numeric_columns
from .encoders import CategoryEncoder
from .imputers import MissingImputer
from .outliers import OutlierClipper
from .pipeline import DEFAULT_CONFIG, Preprocessor, build_pipeline
from .scalers import NumericScaler
from .schema import standardize_column_names, to_numeric
from .text import normalize_categories

__all__ = [
    # Pipeline tổng hợp
    "Preprocessor", "build_pipeline", "DEFAULT_CONFIG",
    # Transformer (kế thừa sklearn)
    "ColumnNameCleaner", "TextCleaner", "TypeCaster", "CategoryMerger",
    "MissingImputer", "OutlierClipper", "CategoryEncoder", "NumericScaler",
    "BaseTransformer", "SchemaError", "SchemaWarning",
    # Hàm tiện ích
    "standardize_column_names", "to_numeric", "normalize_categories",
    "column_types", "detect_numeric_columns", "detect_date_columns",
]
