"""Test cho Preprocessor: config, chạy đầu-cuối, lưu / nạp, các lỗi khi chạy thật."""

import numpy as np
import pandas as pd
import pytest

import data_processing as dp


def make_raw() -> pd.DataFrame:
    return pd.DataFrame({
        "Mã KH": [1, 2, 3, 4, 5, 6],
        "Thành Phố": [" HN", "Ha Noi", "Sài Gòn", "hcm", "N/A", "Huế"],
        "Giá ($)": ["1,200", "800", "(50)", "300", None, "999,999"],
        "Ngày Đặt": ["03/04/2024", "2024-05-06", "07/08/2024", "abc", "01/01/2024", "02/02/2024"],
        "Tuổi": [25, 30, 35, 40, 45, 50],
    })


CONFIG = {
    "exclude": ["ma_kh"],
    "merge_categories": {"mapping": {"thanh_pho": {"Hà Nội": ["HN"], "TP.HCM": ["HCM", "Sài Gòn"]}}},
    "impute": {"add_indicator": True},
    "outliers": True,
    "scale": {"method": "robust"},
}


def test_default_config_runs_end_to_end():
    out = dp.Preprocessor().fit_transform(make_raw())
    assert out["gia"].dtype == "float64" and out["gia"].notna().all()
    assert str(out["ngay_dat"].dtype).startswith("datetime64")
    assert {"thanh_pho_UNKNOWN", "thanh_pho_HN"} <= set(out.columns)    # mặc định không gộp biến thể


def test_production_batch_with_unseen_category_and_new_missing():
    pre = dp.Preprocessor(CONFIG)
    train_out = pre.fit_transform(make_raw())
    new = pd.DataFrame({"Mã KH": [7], "Thành Phố": ["Đà Nẵng"], "Giá ($)": ["5,000"],
                        "Ngày Đặt": ["10/10/2024"], "Tuổi": [None]})
    out = pre.transform(new)
    assert list(out.columns) == list(train_out.columns)                 # cùng cấu trúc cột
    assert out.filter(like="thanh_pho_").drop(columns="thanh_pho_was_missing").eq(0).all(axis=None)
    assert out["tuoi"].notna().all()                                     # được điền dù train không thiếu
    assert out["ma_kh"].iloc[0] == 7                                     # cột exclude giữ nguyên


def test_schema_error_when_production_data_is_missing_a_column():
    pre = dp.Preprocessor().fit(make_raw())
    with pytest.raises(dp.SchemaError, match="Tuổi"):
        pre.transform(make_raw().drop(columns="Tuổi"))


def test_save_and_load_give_identical_output(tmp_path):
    pre = dp.Preprocessor(CONFIG)
    expected = pre.fit_transform(make_raw())
    loaded = dp.Preprocessor.load(pre.save(tmp_path / "pre.joblib"))
    pd.testing.assert_frame_equal(loaded.transform(make_raw()), expected)


def test_load_rejects_other_objects(tmp_path):
    import joblib
    joblib.dump({"not": "a preprocessor"}, tmp_path / "x.joblib")
    with pytest.raises(TypeError):
        dp.Preprocessor.load(tmp_path / "x.joblib")


def test_from_yaml(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("exclude: [ma_kh]\nencode:\n  method: ordinal\nscale: true\n", encoding="utf-8")
    out = dp.Preprocessor.from_yaml(path).fit_transform(make_raw())
    assert "thanh_pho" in out and out["thanh_pho"].dtype == "float64"
    assert out["tuoi"].mean() == pytest.approx(0)


def test_invalid_config_is_reported_clearly():
    with pytest.raises(ValueError, match="khóa không hợp lệ"):
        dp.Preprocessor({"imputer": True}).fit(make_raw())
    with pytest.raises(ValueError, match="'impute' có tham số không hợp lệ"):
        dp.Preprocessor({"impute": {"strategy": "median"}}).fit(make_raw())


def test_target_encoding_through_preprocessor():
    raw = pd.concat([make_raw()] * 5, ignore_index=True)
    y = pd.Series(np.arange(len(raw)) % 2)
    out = dp.Preprocessor({"encode": {"method": "target"}}).fit_transform(raw, y)
    assert out["thanh_pho"].dtype == "float64"


def test_preprocessor_handles_missing_in_boolean_and_binary_at_transform():
    train = pd.DataFrame({
        "remote": [True, True, False, True],
        "flag": [0, 0, 1, 0],
        "discount": [True, False, None, True],   # object có sẵn NaN -> vẫn là categorical
    })
    pre = dp.Preprocessor().fit(train)
    new = pd.DataFrame({
        "remote": [False, None],
        "flag": [1.0, np.nan],
        "discount": [None, False],
    })
    out = pre.transform(new)
    assert out["remote"].tolist() == [False, True]
    assert out["flag"].tolist() == [1.0, 0.0]
    assert {"discount_True", "discount_False", "discount_UNKNOWN"} <= set(out.columns)
