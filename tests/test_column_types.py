"""Test cho phân loại cột."""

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
    assert dp.column_types(make_typed()) == {
        "numeric": ["so_luong", "gia"],
        "categorical": ["thanh_pho"],
        "temporal": ["ngay"],
        "boolean": ["da_tt"],
        "id": ["ma_kh", "ma_don"],
        "text": ["ghi_chu"],
    }


def test_numeric_zero_one_columns_are_boolean():
    types = dp.column_types(pd.DataFrame({"flag": [0, 1, 1, 0], "score": [0, 1, 2, 3]}))
    assert types["boolean"] == ["flag"] and types["numeric"] == ["score"]


def test_small_tables_are_not_mistaken_for_id():
    df = pd.DataFrame({"city": ["HN", "HCM", "DN"], "ma_kh": [1, 2, 3]})
    assert dp.column_types(df)["id"] == []


def test_overrides_fix_wrong_guess():
    types = dp.column_types(make_typed(), overrides={"categorical": "so_luong"})
    assert "so_luong" in types["categorical"] and "so_luong" not in types["numeric"]
    with pytest.raises(ValueError):
        dp.column_types(make_typed(), overrides={"khong_co_loai_nay": "gia"})
