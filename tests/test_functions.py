"""Test cho các hàm làm sạch: tên cột, số, category, tự nhận diện."""

import pandas as pd
import pytest

import data_processing as dp


# ---------- standardize_column_names ----------

def test_standardize_column_names():
    df = pd.DataFrame(columns=["Ngày Sinh ", "totalPrice($)", "ngay sinh"])
    assert list(dp.standardize_column_names(df).columns) == ["ngay_sinh", "total_price", "ngay_sinh_2"]


# ---------- to_numeric ----------

def test_to_numeric_handles_symbols_percent_and_accounting():
    df = pd.DataFrame({"a": ["$1,234.5", "15%", "(20)", "abc", None]})
    out = dp.to_numeric(df, "a", percent_to_fraction=True)
    assert out["a"].tolist()[:3] == [1234.5, 0.15, -20.0]
    assert out["a"].iloc[3:].isna().all()


def test_to_numeric_vietnamese_format():
    df = pd.DataFrame({"a": ["1.234,5 ₫"]})
    out = dp.to_numeric(df, "a", thousands_sep=".", decimal_sep=",")
    assert out["a"].iloc[0] == 1234.5


def test_to_numeric_accepts_column_type_names():
    df = pd.DataFrame({"gia": ["1,200", "300"], "so": [1, 2]})
    out = dp.to_numeric(df, "categorical")          # cột chữ "gia" thuộc loại categorical
    assert out["gia"].tolist() == [1200.0, 300.0]


# ---------- normalize_categories ----------

def test_normalize_categories_ignores_case_and_accents():
    df = pd.DataFrame({"city": ["HN", "ha noi", "Hà  Nội", "Huế", None]})
    out = dp.normalize_categories(
        df, "city", {"Hà Nội": ["HN"]}, unmatched="replace", replacement="Khác"
    )
    assert out["city"].tolist()[:4] == ["Hà Nội", "Hà Nội", "Hà Nội", "Khác"]
    assert pd.isna(out["city"].iloc[4])


# ---------- detect_* ----------

def test_detect_numeric_columns_keeps_leading_zero_codes_as_text():
    df = pd.DataFrame({
        "gia": ["1,200", "(50)", "300"],
        "zip": ["01000", "70000", "50000"],
        "city": ["HN", "HCM", "DN"],
    })
    assert dp.detect_numeric_columns(df) == ["gia"]


def test_detect_date_columns():
    df = pd.DataFrame({
        "ngay": ["03/04/2024", "2024-05-06", "07/08/2024", "abc", "01/01/2025"],
        "city": ["HN", "HCM", "DN", "HN", "HUE"],
    })
    assert dp.detect_date_columns(df) == ["ngay"]


# ---------- chung ----------

def test_wrong_column_name_suggests_the_right_one():
    df = pd.DataFrame({"gia": ["1"], "thanh_pho": ["HN"]})
    with pytest.raises(KeyError, match="'gia'"):
        dp.to_numeric(df, "Giá ($)")                            # tên gốc trước khi đổi
    with pytest.raises(KeyError, match="'thanh_pho'"):
        dp.normalize_categories(df, "thanh_phoo", {})           # gõ sai tên cột
    with pytest.raises(KeyError, match="'numeric'"):
        dp.to_numeric(df, "numerc")                             # gõ sai tên loại


def test_functions_do_not_modify_input():
    df = pd.DataFrame({"Giá": ["1,200", " x "]})
    snapshot = df.copy()
    dp.standardize_column_names(df)
    dp.to_numeric(df, "Giá")
    dp.normalize_categories(df, "Giá", {"X": ["x"]})
    pd.testing.assert_frame_equal(df, snapshot)


def test_to_numeric_removes_footnotes():
    df = pd.DataFrame({"a": ["$229,100,000[b]", "1[4]", "10[7]", "2[c]", "56 †", "7*"]})
    assert dp.to_numeric(df, "a")["a"].tolist() == [229100000.0, 1.0, 10.0, 2.0, 56.0, 7.0]


def test_detect_numeric_columns_with_footnotes():
    df = pd.DataFrame({"gross": ["$780,000,000", "$229,100,000[b]", "$167,700,000[e]"] * 7,
                       "peak": ["1", "1[4]", "2[c]"] * 7})
    assert dp.detect_numeric_columns(df) == ["gross", "peak"]


def test_detect_date_columns_with_dots():
    df = pd.DataFrame({
        "ngay_cham": ["03.04.2024", "05.06.2024", "07.08.2024", "abc", "01.02.2025"],
        "city": ["HN", "HCM", "DN", "HN", "HUE"],
    })
    assert dp.detect_date_columns(df) == ["ngay_cham"]


def test_detect_date_columns_ignores_plain_numbers_and_decimals():
    df = pd.DataFrame({
        "nam_ban": ["1990", "1995", "2000", "2005", "2010", "2015", "2020", "2021", "2022", "err1", "err2"],
        "so_thap_phan": ["2024.5", "2023.1", "2022.4", "2021.8", "2020.2", "2019.6", "2018.9", "2017.3", "2016.7", "err1", "err2"],
    })
    assert dp.detect_date_columns(df) == []
