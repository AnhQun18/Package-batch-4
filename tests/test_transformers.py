"""Test cho từng transformer: fit trên train, transform trên test / dữ liệu thật."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import data_processing as dp


# ---------- base: schema & DataFrame ----------

def test_output_is_always_dataframe_and_works_in_sklearn_pipeline():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": ["x", "y", None]})
    pipe = Pipeline([("impute", dp.MissingImputer()), ("encode", dp.CategoryEncoder())])
    pipe.set_output(transform="pandas")
    out = pipe.fit_transform(df)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == list(pipe.get_feature_names_out())


def test_transform_reports_missing_column():
    imputer = dp.MissingImputer().fit(pd.DataFrame({"a": [1.0], "b": [2.0]}))
    with pytest.raises(dp.SchemaError, match="thiếu cột.*'b'"):
        imputer.transform(pd.DataFrame({"a": [1.0]}))


def test_transform_reports_wrong_dtype():
    imputer = dp.MissingImputer().fit(pd.DataFrame({"a": [1.0, 2.0]}))
    with pytest.raises(dp.SchemaError, match="'a' lúc fit là numeric, giờ là text"):
        imputer.transform(pd.DataFrame({"a": ["x", "y"]}))


def test_extra_columns_are_dropped_with_warning_and_order_follows_fit():
    imputer = dp.MissingImputer().fit(pd.DataFrame({"a": [1.0], "b": [2.0]}))
    with pytest.warns(dp.SchemaWarning, match="'extra'"):
        out = imputer.transform(pd.DataFrame({"b": [5.0], "extra": [0], "a": [1.0]}))
    assert list(out.columns) == ["a", "b"]


def test_schema_warning_can_be_turned_into_error():
    import warnings
    imputer = dp.MissingImputer().fit(pd.DataFrame({"a": [1.0]}))
    with warnings.catch_warnings():
        warnings.simplefilter("error", dp.SchemaWarning)
        with pytest.raises(dp.SchemaWarning):
            imputer.transform(pd.DataFrame({"a": [1.0], "extra": [0]}))


def test_all_missing_column_does_not_trigger_dtype_error():
    imputer = dp.MissingImputer().fit(pd.DataFrame({"city": ["HN", "HCM"]}))
    out = imputer.transform(pd.DataFrame({"city": [np.nan, np.nan]}))   # cột toàn rỗng -> float
    assert out["city"].tolist() == ["UNKNOWN", "UNKNOWN"]


# ---------- cleaners ----------

def test_column_name_cleaner():
    out = dp.ColumnNameCleaner().fit_transform(pd.DataFrame(columns=["Giá ($)", "totalPrice"]))
    assert list(out.columns) == ["gia", "total_price"]


def test_text_cleaner_strips_and_marks_missing_tokens():
    df = pd.DataFrame({"city": ["  Hà   Nội ", "N/A", "", "-", "HCM"], "n": [1, 2, 3, 4, 5]})
    out = dp.TextCleaner().fit_transform(df)
    assert out["city"].tolist()[0] == "Hà Nội"
    assert out["city"].isna().tolist() == [False, True, True, True, False]
    assert out["n"].tolist() == [1, 2, 3, 4, 5]


def test_type_caster_learns_columns_on_train():
    train = pd.DataFrame({
        "gia": ["1,200", "(50)", "300"],
        "zip": ["01000", "70000", "50000"],
        "ngay": ["03/04/2024", "2024-05-06", "07/08/2024"],
    })
    caster = dp.TypeCaster().fit(train)
    assert caster.numeric_columns_ == ["gia"] and caster.date_columns_ == ["ngay"]
    out = caster.transform(pd.DataFrame({"gia": ["lỗi"], "zip": ["02000"], "ngay": ["01/02/2025"]}))
    assert np.isnan(out["gia"].iloc[0])                  # cột vẫn là số dù batch mới toàn lỗi
    assert out["zip"].iloc[0] == "02000"                 # mã có số 0 đầu giữ là chữ
    assert out["ngay"].iloc[0] == pd.Timestamp("2025-02-01")


def test_type_caster_vietnamese_numbers():
    out = dp.TypeCaster(dates=None, vietnamese_numbers=True).fit_transform(
        pd.DataFrame({"gia": ["1.234,5 ₫", "2.000 ₫"]}))
    assert out["gia"].tolist() == [1234.5, 2000.0]


def test_category_merger():
    df = pd.DataFrame({"city": ["HN", "ha noi", "Huế"]})
    out = dp.CategoryMerger({"city": {"Hà Nội": ["HN"]}}, others="Khác").fit_transform(df)
    assert out["city"].tolist() == ["Hà Nội", "Hà Nội", "Khác"]


# ---------- imputers ----------

def test_imputer_fills_columns_that_had_no_missing_in_train():
    train = pd.DataFrame({"age": [20.0, 30.0, 40.0], "city": ["HN", "HN", "HCM"]})
    imputer = dp.MissingImputer().fit(train)
    out = imputer.transform(pd.DataFrame({"age": [np.nan], "city": [None]}))
    assert out["age"].iloc[0] == 30.0                    # median của train
    assert out["city"].iloc[0] == "UNKNOWN"


def test_imputer_strategies_and_indicator_columns_are_stable():
    train = pd.DataFrame({"age": [20.0, np.nan, 40.0, 40.0], "city": ["HN", None, "HN", "HCM"]})
    imputer = dp.MissingImputer(numeric="mean", categorical="most_frequent", add_indicator=True).fit(train)
    out = imputer.transform(pd.DataFrame({"age": [1.0], "city": ["HN"]}))   # không thiếu gì
    assert list(out.columns) == ["age", "city", "age_was_missing", "city_was_missing"]
    filled = imputer.transform(train)
    assert filled["age"].iloc[1] == pytest.approx(100 / 3) and filled["city"].iloc[1] == "HN"


def test_imputer_skips_id_and_rejects_bad_strategy():
    df = pd.DataFrame({"ma_don": [f"DH{i:03d}" for i in range(30)], "x": [1.0] * 29 + [np.nan]})
    df.loc[0, "ma_don"] = None
    out = dp.MissingImputer().fit_transform(df)
    assert pd.isna(out.loc[0, "ma_don"]) and out["x"].notna().all()
    with pytest.raises(ValueError):
        dp.MissingImputer(numeric="mode").fit(df)


# ---------- outliers ----------

def test_outlier_clipper_uses_train_bounds():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    clipper = dp.OutlierClipper().fit(train)
    lower, upper = clipper.bounds_["x"]
    out = clipper.transform(pd.DataFrame({"x": [-100.0, 100.0]}))
    assert out["x"].tolist() == [lower, upper]


def test_outlier_clipper_skips_binary_and_constant_columns():
    df = pd.DataFrame({"flag": [0, 1, 0, 1], "const": [5.0] * 4, "x": [1.0, 2.0, 3.0, 50.0]})
    assert list(dp.OutlierClipper().fit(df).bounds_) == ["x"]


# ---------- encoders ----------

@pytest.mark.parametrize("method, expected", [
    ("onehot", {"city_HCM": 0.0, "city_HN": 0.0}),
    ("ordinal", {"city": -1.0}),
    ("frequency", {"city": 0.0}),
])
def test_encoder_handles_unseen_category(method, expected):
    train = pd.DataFrame({"city": ["HN", "HN", "HCM"]})
    encoder = dp.CategoryEncoder(method=method).fit(train)
    out = encoder.transform(pd.DataFrame({"city": ["Đà Nẵng"]}))
    assert out.iloc[0].to_dict() == expected


def test_onehot_max_categories_groups_rare_values():
    train = pd.DataFrame({"c": ["a"] * 5 + ["b"] * 3 + ["c", "d"]})
    out = dp.CategoryEncoder(max_categories=3).fit_transform(train)
    assert list(out.columns) == ["c_a", "c_b", "c_infrequent_sklearn"]


def test_target_encoder_needs_y_and_handles_unseen():
    train = pd.DataFrame({"city": ["HN", "HCM"] * 10})
    y = pd.Series([1, 0] * 10)
    with pytest.raises(ValueError, match="cần truyền y"):
        dp.CategoryEncoder(method="target").fit(train)
    encoder = dp.CategoryEncoder(method="target")
    encoded = encoder.fit_transform(train, y)
    assert encoded["city"].between(0, 1).all()
    unseen = encoder.transform(pd.DataFrame({"city": ["Huế"]}))["city"].iloc[0]
    assert unseen == pytest.approx(y.mean())


# ---------- scalers ----------

def test_standard_scaler_ignores_onehot_and_id():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "flag": [0, 1, 0]})
    out = dp.NumericScaler().fit_transform(df)
    assert out["x"].mean() == pytest.approx(0) and out["flag"].tolist() == [0, 1, 0]


def test_log1p_rejects_negative_training_data():
    with pytest.raises(ValueError, match="không âm"):
        dp.NumericScaler(method="log1p").fit(pd.DataFrame({"x": [-5.0, 1.0, 2.0]}))
    out = dp.NumericScaler(method="log1p").fit(pd.DataFrame({"x": [0.0, 1.0, 9.0]})).transform(
        pd.DataFrame({"x": [-3.0, 9.0]}))
    assert out["x"].tolist() == [0.0, pytest.approx(np.log(10))]


def test_onehot_falls_back_to_frequency_for_high_cardinality():
    train = pd.DataFrame({"year": [str(2000 + i) for i in range(16)] + ["2000"] * 4,
                          "artist": ["A", "B", "C", "D"] * 5})
    with pytest.warns(UserWarning, match="frequency"):
        encoder = dp.CategoryEncoder().fit(train)
    assert encoder.frequency_columns_ == ["year"] and encoder.sklearn_columns_ == ["artist"]
    out = encoder.transform(pd.DataFrame({"year": ["2000", "2099"], "artist": ["A", "Z"]}))
    assert out["year"].tolist() == [0.25, 0.0]                          # 2099 chưa từng thấy -> 0
    assert list(out.columns) == ["artist_A", "artist_B", "artist_C", "artist_D", "year"]


def test_high_cardinality_fallback_can_be_disabled():
    train = pd.DataFrame({"year": [str(2000 + i) for i in range(16)]})
    out = dp.CategoryEncoder(max_unique_ratio=None).fit_transform(train)
    assert out.shape[1] == 16


def test_imputer_handles_boolean_and_binary_missing_values():
    train = pd.DataFrame({
        "is_vip": [True, True, False],
        "has_card": pd.Series([False, False, pd.NA], dtype="boolean"),
        "flag": [0, 0, 1],
    })
    imputer = dp.MissingImputer().fit(train)
    assert imputer.fill_values_ == {"is_vip": True, "has_card": False, "flag": 0}

    test = pd.DataFrame({
        "is_vip": [False, None],
        "has_card": pd.Series([True, pd.NA], dtype="boolean"),
        "flag": [1.0, np.nan],
    })
    out = imputer.transform(test)
    assert out["is_vip"].tolist() == [False, True]
    assert out["has_card"].tolist() == [True, False]
    assert out["flag"].tolist() == [1.0, 0.0]


def test_align_schema_rejects_string_for_boolean_column():
    imputer = dp.MissingImputer().fit(pd.DataFrame({"is_vip": [True, False]}))
    with pytest.raises(dp.SchemaError, match="'is_vip' lúc fit là boolean, giờ là text"):
        imputer.transform(pd.DataFrame({"is_vip": ["True", "False"]}))
    with pytest.raises(dp.SchemaError, match="'is_vip' lúc fit là boolean, giờ là text"):
        imputer.transform(pd.DataFrame({"is_vip": [True, "abc"]}))
