"""Test cho phân loại cột và chọn cột theo loại trong Cleaner."""

import numpy as np
import pandas as pd
import pytest

import data_processing as dp

N = 30


def make_typed() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "ma_kh": range(1, N + 1),                                        # id (số, tên gợi ý id)
        "so_luong": rng.integers(1, 1000, N),                            # numeric
        "gia": rng.normal(100, 10, N),                                   # numeric
        "thanh_pho": rng.choice(["HN", "HCM", "DN"], N),                 # categorical
        "ngay": pd.date_range("2024-01-01", periods=N),                  # temporal
        "da_tt": pd.array(rng.choice([True, False], N), dtype="boolean"),  # boolean
        "ma_don": [f"DH{i:04d}" for i in range(N)],                       # id (chữ, mỗi dòng 1 mã)
        "ghi_chu": [f"Khách hàng yêu cầu giao trước {i} giờ chiều nhé" for i in range(N)],  # text
    })


def test_column_types_infers_every_kind():
    types = dp.column_types(make_typed())
    assert types == {
        "numeric": ["so_luong", "gia"],
        "categorical": ["thanh_pho"],
        "temporal": ["ngay"],
        "boolean": ["da_tt"],
        "id": ["ma_kh", "ma_don"],
        "text": ["ghi_chu"],
    }


def test_numeric_zero_one_columns_are_boolean():
    df = pd.DataFrame({"flag": [0, 1, 1, 0], "score": [0, 1, 2, 3]})
    types = dp.column_types(df)
    assert types["boolean"] == ["flag"] and types["numeric"] == ["score"]


def test_small_tables_are_not_mistaken_for_id():
    df = pd.DataFrame({"city": ["HN", "HCM", "DN"], "ma_kh": [1, 2, 3]})
    assert dp.column_types(df)["id"] == []


def test_overrides_fix_wrong_guess():
    types = dp.column_types(make_typed(), overrides={"categorical": "so_luong"})
    assert "so_luong" in types["categorical"] and "so_luong" not in types["numeric"]
    with pytest.raises(ValueError):
        dp.column_types(make_typed(), overrides={"khong_co_loai_nay": "gia"})


def test_select_by_type_name_in_cleaner():
    df = make_typed()
    df.loc[0, ["gia", "thanh_pho", "ngay", "ma_don"]] = [np.nan, np.nan, pd.NaT, np.nan]
    out = (
        dp.Cleaner()
        .fill_missing("numeric")
        .fill_missing("categorical", value="Unknown")
        .fit_transform(df)
    )
    assert out["gia"].notna().all()
    assert out.loc[0, "thanh_pho"] == "Unknown"
    assert pd.isna(out.loc[0, "ngay"]) and pd.isna(out.loc[0, "ma_don"])  # không bị đụng tới


def test_default_fill_skips_id_text_and_temporal():
    df = make_typed()
    df.loc[0, ["gia", "ma_don", "ghi_chu", "ngay"]] = [np.nan, np.nan, np.nan, pd.NaT]
    out = dp.Cleaner().fill_missing().fit_transform(df)
    assert out["gia"].notna().all()
    assert out[["ma_don", "ghi_chu", "ngay"]].iloc[0].isna().all()


def test_fill_temporal_with_auto_gives_helpful_error():
    df = make_typed()
    df.loc[0, "ngay"] = pd.NaT
    with pytest.raises(ValueError, match="fill_forward"):
        dp.Cleaner().fill_missing("ngay").fit_transform(df)


def test_default_outliers_skip_id_columns():
    df = make_typed()
    df.loc[0, "ma_kh"] = 10**9                                   # "outlier" giả trên cột ID
    out = dp.Cleaner().handle_outliers().fit_transform(df)
    assert out.loc[0, "ma_kh"] == 10**9


def test_set_types_and_auto_cleaner_key():
    df = make_typed()
    out = dp.Cleaner().set_types(id="so_luong").handle_outliers().fit_transform(df)
    pd.testing.assert_series_equal(out["so_luong"], df["so_luong"])

    cleaner = dp.auto_cleaner(key="ma_kh")
    cleaner.fit(df)
    assert "id: ma_kh" in str(cleaner.report())


def test_wrong_column_name_suggests_the_right_one():
    df = pd.DataFrame({"gia": [1.0], "thanh_pho": ["HN"]})
    with pytest.raises(KeyError, match="'gia'"):
        dp.Cleaner().fill_missing("Giá ($)").fit_transform(df)    # tên gốc trước khi đổi
    with pytest.raises(KeyError, match="'thanh_pho'"):
        dp.Cleaner().fill_missing("thanh_phoo").fit_transform(df)  # gõ sai


def test_outliers_on_text_column_gives_clear_error():
    with pytest.raises(TypeError, match="cột số"):
        dp.Cleaner().handle_outliers("t").fit_transform(pd.DataFrame({"t": ["a", "b"]}))


def test_mixing_type_names_and_column_names():
    df = make_typed()
    df.loc[0, ["gia", "thanh_pho"]] = [np.nan, np.nan]
    out = dp.Cleaner().add_missing_flags(["numeric", "thanh_pho"]).fit_transform(df)
    assert {"gia_was_missing", "thanh_pho_was_missing"} <= set(out.columns)
