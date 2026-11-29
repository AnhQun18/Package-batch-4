"""Test cho auto_clean, Cleaner và báo cáo."""

import numpy as np
import pandas as pd
import pytest

import data_processing as dp


def make_raw() -> pd.DataFrame:
    return pd.DataFrame({
        "Mã KH": [1, 1, 2, 3, 4, 5],
        "Thành Phố": [" HN", "Ha Noi", "Sài Gòn", "hcm", "N/A", "Huế"],
        "Giá ($)": ["1,200", "1,200", "(50)", "300", "-999", "999,999"],
        "Ngày Đặt": ["03/04/2024", "03/04/2024", "2024-05-06", "07/08/2024", "abc", "01/01/2099"],
        "Đã TT": ["Yes", "yes", "No", "no", "Yes", None],
        "Mã bưu chính": ["01000", "01000", "70000", "70000", "50000", "53000"],
        "Ghi chú": [None] * 6,
    })


# ---------- auto_clean ----------

def test_auto_clean_fixes_common_problems(capsys):
    clean = dp.auto_clean(make_raw(), key="Mã KH")

    assert list(clean.columns) == ["ma_kh", "thanh_pho", "gia", "ngay_dat", "da_tt", "ma_buu_chinh"]
    assert clean["gia"].dtype == "float64"
    assert str(clean["ngay_dat"].dtype).startswith("datetime64")
    assert clean["da_tt"].dtype == "boolean"
    assert clean["ma_buu_chinh"].tolist()[0] == "01000"     # mã có số 0 đầu giữ là chữ
    assert clean["ma_kh"].is_unique
    assert "BÁO CÁO LÀM SẠCH" in capsys.readouterr().out


def test_auto_cleaner_can_be_extended_in_any_order():
    cleaner = dp.auto_cleaner(key="ma_kh").fill_missing("thanh_pho", value="Unknown")
    clean = cleaner.fit_transform(make_raw())
    assert clean["thanh_pho"].isna().sum() == 0


# ---------- Cleaner: thứ tự ----------

def test_steps_run_in_correct_order_regardless_of_insertion_order():
    raw = pd.DataFrame({"city": ["HN", "Ha Noi", None, "HN"]})
    cleaner = (
        dp.Cleaner()
        .fill_missing("city")                            # thêm trước, nhưng chạy sau
        .merge_variants("city", {"Hà Nội": ["HN"]})
    )
    out = cleaner.fit_transform(raw)
    assert out["city"].tolist() == ["Hà Nội"] * 4


def test_repr_lists_steps_in_execution_order():
    cleaner = dp.Cleaner().fill_missing("x").standardize_names()
    text = repr(cleaner)
    assert text.index("Chuẩn hóa tên cột") < text.index("Điền missing")


# ---------- Cleaner: học trên train, áp dụng cho test ----------

def test_transform_reuses_what_was_learned_on_train():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0, np.nan], "const": [1] * 6})
    test = pd.DataFrame({"x": [np.nan, 1000.0, 2.0], "const": [1, 2, 3]})

    cleaner = (
        dp.Cleaner()
        .drop_useless_columns()
        .handle_outliers("x", action="clip")
        .add_missing_flags("x")
        .fill_missing("x")
    )
    train_out = cleaner.fit_transform(train)
    test_out = cleaner.transform(test)

    assert list(test_out.columns) == list(train_out.columns)      # cùng cấu trúc cột
    assert "const" not in test_out                                 # xóa theo quyết định trên train
    upper = dp.compute_outlier_bounds(train["x"])[1]
    assert test_out["x"].iloc[1] == pytest.approx(upper)          # ngưỡng của train
    assert test_out["x"].iloc[0] == train_out["x"].median()        # median của train
    assert test_out["x_was_missing"].tolist() == [1, 0, 0]


def test_missing_flags_exist_in_test_even_without_missing():
    cleaner = dp.Cleaner().add_missing_flags()
    cleaner.fit(pd.DataFrame({"a": [1, None]}))
    out = cleaner.transform(pd.DataFrame({"a": [1, 2]}))
    assert out["a_was_missing"].tolist() == [0, 0]


def test_auto_detected_types_are_fixed_by_train():
    cleaner = dp.Cleaner().fix_numbers()
    cleaner.fit(pd.DataFrame({"a": ["1", "2"]}))
    out = cleaner.transform(pd.DataFrame({"a": ["3", "lỗi"]}))
    assert out["a"].iloc[0] == 3.0 and np.isnan(out["a"].iloc[1])


def test_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        dp.Cleaner().fill_missing().transform(pd.DataFrame({"a": [1]}))


# ---------- Cleaner: từng bước ----------

def test_fill_missing_by_group_and_constant():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1.0, np.nan, np.nan], "t": ["x", None, None]})
    out = dp.Cleaner().fill_missing("v", by="g").fill_missing("t", value="?").fit_transform(df)
    assert out["v"].tolist() == [1.0, 1.0, 1.0]
    assert out["t"].tolist() == ["x", "?", "?"]


def test_treat_as_missing_matches_numbers_and_text():
    df = pd.DataFrame({"a": ["-999", "5"]})
    out = dp.Cleaner().treat_as_missing(-999).fix_numbers("a").fit_transform(df)
    assert out["a"].isna().tolist() == [True, False]


def test_remove_duplicates_keeps_newest():
    df = pd.DataFrame({"id": [1, 1], "updated": [2, 5], "v": ["old", "new"]})
    out = dp.Cleaner().remove_duplicates(key="id", newest_by="updated").fit_transform(df)
    assert out["v"].tolist() == ["new"]


def test_limit_values_and_require():
    df = pd.DataFrame({"age": [-1, 30], "start": [1, 5], "end": [2, 3]})
    out = (
        dp.Cleaner()
        .limit_values("age", min=0, max=120)
        .require("end >= start", name="end_after_start")
        .fit_transform(df)
    )
    assert out["age"].isna().tolist() == [True, False]
    assert out["violates_end_after_start"].tolist() == [0, 1]
    with pytest.raises(ValueError):
        dp.Cleaner().require("end >= start", action="error").fit_transform(df)


def test_pipe_runs_custom_function():
    out = dp.Cleaner().pipe(lambda d, n: d.assign(b=d.a * n), 10, label="nhân 10").fit_transform(
        pd.DataFrame({"a": [1]})
    )
    assert out["b"].tolist() == [10]


def test_invalid_action_is_rejected():
    with pytest.raises(ValueError):
        dp.Cleaner().handle_outliers(action="xoa")


# ---------- báo cáo ----------

def test_report_describes_changes():
    cleaner = dp.Cleaner().standardize_names().fix_numbers("gia").remove_duplicates()
    cleaner.fit_transform(pd.DataFrame({"Giá": ["1", "1", "x"]}))
    text = str(cleaner.report())
    assert "'Giá' -> 'gia'" in text
    assert "kiểu object -> float64" in text and "1 ô thành rỗng" in text
    assert "xóa 1 dòng" in text
    assert set(cleaner.report().to_frame().columns) == {"step_number", "step", "change"}
