# modeling — Hướng dẫn sử dụng

Tìm tham số cho LightGBM / XGBoost / CatBoost trên bài **phân loại nhị phân (target 0/1)**, và chọn trial **tốt và ổn định**, không chỉ trial có điểm cao nhất.

## 1. Cài đặt

Copy thư mục `modeling/` vào repo mới (cạnh code của bạn), rồi:

```powershell
pip install pandas numpy scikit-learn optuna
pip install lightgbm xgboost catboost   # chỉ cài model bạn dùng
```

```python
from modeling import BoosterTuner, StableTuner, make_booster_fns, DEFAULT_SPACES, binary_metrics
```

Thư mục này không import gì từ dự án propensity.

## 2. Cách dùng nhanh nhất với class `BoosterTuner` (Khuyên dùng)

Thay vì phải gọi 3 hàm liên tiếp (`make_booster_fns`, `StableTuner.run`, `tuner.pick` / `tuner.params_of`), class **`BoosterTuner`** gom toàn bộ quy trình tối ưu vào một lớp duy nhất, chỉ cần truyền tham số 1 lần và có sẵn các giá trị mặc định phổ biến nhất:
- `model`: mặc định `"lightgbm"`
- `metric`: mặc định `"roc_auc"` (tự động suy ra hướng tối ưu `higher_is_better`)
- `space`: mặc định `DEFAULT_SPACES[model]`
- `n_trials`: mặc định `20`
- `n_estimators`: mặc định `100`
- `early_stopping_rounds`: mặc định `15`
- `seed`: mặc định `42`
- `fit_best`: mặc định `True` (tự fit model với bộ tham số tốt nhất)

Đầu vào: `train` và `val` là DataFrame đã chia sẵn, mỗi dòng một đối tượng, cột target là 0/1.

```python
from modeling import BoosterTuner

# Cách 1: Truyền dữ liệu và fit trực tiếp
tuner = BoosterTuner(
    train, val,
    target_col="churned",
    exclude_cols=["customer_id"],      # cột không đưa vào model
    group_col="month",                 # tuỳ chọn: đo độ ổn định giữa các nhóm
    n_trials=20,                       # số lượt thử nghiệm (mặc định 20)
).fit()

# Xem kết quả trực tiếp từ thuộc tính:
print("Siêu tham số tối ưu:", tuner.best_params)
print("Điểm validation tốt nhất:", tuner.best_score)
print("Bảng tất cả trials:", tuner.trial_table)

# Dự đoán xác suất hoặc nhãn trực tiếp bằng model tốt nhất:
probas = tuner.predict_proba(val)
preds = tuner.predict(val, threshold=0.5)

# Đánh giá toàn bộ metric:
metrics = tuner.evaluate(val)
```

Hoặc cấu hình tuner trước rồi fit sau:
```python
tuner = BoosterTuner(model="lightgbm", metric="roc_auc", n_trials=10)
tuner.fit(train, val, target_col="churned", exclude_cols=["customer_id"])
```

---

## 3. Cách dùng nâng cao (Gom 3 bước thủ công: `make_booster_fns` + `StableTuner`)

Nếu muốn can thiệp sâu vào hàm fit/score hoặc tùy biến logic chạy, bạn có thể gọi thủ công từng thành phần:

```python
from modeling import StableTuner, make_booster_fns, DEFAULT_SPACES

# Bước 1: Tạo hàm fit và score
fit_fn, score_fn = make_booster_fns(
    train, val,
    target_col="churned",
    model="lightgbm",
    exclude_cols=["customer_id"],
    group_col="month",
)

# Bước 2: Chạy StableTuner
tuner = StableTuner(DEFAULT_SPACES["lightgbm"], metric="roc_auc", n_trials=50)
table = tuner.run(fit_fn, score_fn)    # DataFrame: 1 dòng mỗi trial, tốt nhất xếp đầu

# Bước 3: Chọn trial tối ưu theo quy tắc 1-SE
best = tuner.pick(table)               # trial đơn giản nhất mà điểm vẫn trong khoảng 1 SE
params = tuner.params_of(best)         # {"num_leaves": 31, "learning_rate": 0.05, ...}
best_model = fit_fn(params)            # Fit mô hình tốt nhất
```

---

## 4. `make_booster_fns` — tạo hàm fit và chấm điểm

```python
make_booster_fns(train, val, *, target_col, model, metric="roc_auc",
                 feature_cols=None, exclude_cols=(), group_col=None, n_groups=5,
                 top_fraction=0.1, n_estimators=2000, early_stopping_rounds=50,
                 device="cpu", n_jobs=1, seed=42) -> (fit_fn, score_fn)
```

| Tham số | Ý nghĩa |
|---|---|
| `target_col` | Cột target, chỉ nhận giá trị 0 và 1; cả `train` và `val` phải có đủ hai lớp |
| `feature_cols` | Danh sách feature. `None` = mọi cột trừ target, `group_col`, `exclude_cols` |
| `exclude_cols` | Cột bỏ ra (id, ngày...) |
| `metric` | Metric chọn trial: `roc_auc`, `pr_auc`, `precision_top`, `lift_top`, `log_loss`, `brier` |
| `top_fraction` | Tỉ lệ đầu bảng dùng cho `precision_top` / `lift_top` (0.1 = 10% điểm cao nhất) |
| `n_estimators`, `early_stopping_rounds` | Số cây tối đa và số vòng dừng sớm (dừng sớm theo `val`) |
| `device` | `"cpu"` hoặc `"gpu"`. GPU cần bản thư viện có hỗ trợ GPU (LightGBM bản pip thường không có) |
| `n_jobs`, `seed` | Số luồng và seed cố định |

- Cột chữ (`object`/`string`) tự thành categorical, cột bool thành 0/1, giá trị thiếu được các booster tự xử lý.
- Fit trên `train`, dừng sớm và chấm điểm trên `val`. **Không có dữ liệu test nào được đọc.**
- Dữ liệu phải vừa RAM. Hàm không tự lấy mẫu hay chia batch.

## 4. Độ ổn định: `group_col` và `n_groups`

Mỗi trial được chấm trên toàn bộ `val` và trên từng nhóm của `val`; độ lệch chuẩn giữa các nhóm (`score_std`) được lưu cùng trial.

- Có `group_col` (cutoff, tháng, vùng, phân khúc): mỗi giá trị của cột là một nhóm.
- Không có `group_col`: `val` được chia ngẫu nhiên thành `n_groups` phần (mặc định 5).
- Nhóm chỉ có một lớp (metric không tính được) bị bỏ qua khi tính độ lệch.

Nên dùng `group_col` khi dữ liệu có thời gian, vì độ ổn định theo thời gian mới là cái cần kiểm tra.

## 5. `StableTuner` — chạy tìm kiếm

```python
StableTuner(space, *, metric, higher_is_better=True, n_trials, seed=42,
            sampler="random", storage=None, study_name=None, n_startup_trials=10,
            k=5, instability_factor=2.0, rel_tol=0.05,
            std_col="score_std", n_groups_col="n_groups",
            complexity_col="best_iteration", time_col="fit_seconds")
```

**`space`**: `{tên_tham_số: (kind, low, high)}`, `kind` là `"int"`, `"float"` hoặc `"log"` (log-uniform). Có sẵn `DEFAULT_SPACES["lightgbm" | "xgboost" | "catboost"]`; tự đặt thì copy ra rồi sửa:

```python
space = dict(DEFAULT_SPACES["lightgbm"])
space["num_leaves"] = ("int", 8, 64)
```

Tên tham số phải là tham số của model (do `fit_fn` truyền vào model).

**`higher_is_better`**: đặt `False` khi metric là `log_loss` hoặc `brier`. `make_booster_fns` chỉ trả về giá trị metric, **bạn phải tự đặt hướng**:

```python
StableTuner(space, metric="log_loss", higher_is_better=False, n_trials=50)
```

**Các method**

| Method | Việc làm |
|---|---|
| `run(fit_fn, score_fn)` | Chạy các trial còn thiếu, trả về bảng trial |
| `table()` | Bảng các trial đã xong, tốt nhất xếp đầu, có cột `rank` |
| `select(table)` | Mọi trial kèm `status` và `reason` (mục 6) |
| `pick(table)` | Trial đơn giản nhất trong khoảng 1 SE so với trial tốt nhất |
| `params_of(row)` | Tham số của một dòng, đúng kiểu int/float |
| `warm_start_from(name)` | Copy trial của study khác vào study này (mục 7) |

**Bảng trial**: `trial`, `rank`, `value` (điểm trên `val`), các tham số, `best_iteration`, `fit_seconds`, `score_std`, `n_groups`, `val_roc_auc`, `val_pr_auc`, `val_log_loss`, `val_brier`, `val_precision_top`, `val_lift_top`, `warm_start`.

## 6. Chọn trial: `select` và `pick`

```python
marked = tuner.select(table)
marked[["trial", "value", "status", "reason"]]
```

| `status` | Nghĩa |
|---|---|
| `kept` | Một trong `k` trial tốt nhất còn lại (`kept_rank` 1..k) |
| `unstable` | `score_std` lớn hơn `instability_factor` × trung vị `score_std` của mọi trial |
| `duplicate` | Mọi tham số đều gần một trial đã giữ (sai lệch tương đối ≤ `rel_tol`) |
| `beyond_k` | Đã đủ `k` trial được giữ |

`pick(table)`: lấy trial tốt nhất, tính SE = `score_std` / √`n_groups` của nó, rồi chọn trial có `best_iteration` nhỏ nhất (hoà thì `fit_seconds` nhỏ hơn) trong số các trial có điểm trong khoảng 1 SE. Không có `score_std` thì trả về trial tốt nhất.

## 7. Chạy tiếp khi bị ngắt, và TPE

Truyền `storage` và `study_name` thì study lưu vào SQLite; chạy lại cùng tham số sẽ chỉ chạy phần còn thiếu:

```python
storage = "sqlite:///tune.db"
rnd = StableTuner(space, metric="roc_auc", n_trials=40, storage=storage, study_name="lgb_random")
rnd.run(fit_fn, score_fn)

tpe = StableTuner(space, metric="roc_auc", n_trials=30, sampler="tpe",
                  storage=storage, study_name="lgb_tpe")
tpe.warm_start_from("lgb_random")   # TPE bắt đầu từ lịch sử của random
table = tpe.run(fit_fn, score_fn)
```

- `n_trials` là số trial **của sampler này**; trial copy bằng `warm_start_from` không được tính.
- Bảng của study TPE chứa cả các trial đã copy (cột `warm_start=True`). `select` sẽ gắn chúng `duplicate` vì trùng với bản gốc trong study random; dùng `table[~table["warm_start"]]` nếu muốn chỉ xét trial của riêng TPE.
- Chạy tiếp dùng seed `seed + số trial đã có`, nên không lặp lại các lần lấy mẫu cũ.
- Một study đã chạy với metric nào thì không đổi sang metric khác được (`TunerError`). Muốn đổi metric thì dùng `study_name` mới.
- Dùng cùng bộ feature và cùng `train`/`val` cho một study; nếu đổi dữ liệu hay feature, đặt `study_name` mới (ví dụ thêm hash của danh sách feature).
- Không truyền `storage` thì study chỉ nằm trong RAM.

## 8. Dùng với fit và chấm điểm của riêng bạn

`StableTuner` không biết model là gì. Nó chỉ cần hai hàm:

```python
def fit_fn(params: dict) -> model: ...
def score_fn(model) -> tuple[float, dict]:   # (điểm chọn trial, các cột phụ của trial)
    return value, {"best_iteration": 312, "score_std": 0.01, "n_groups": 4}
```

`score_fn` phải trả về đủ các cột mà `select`/`pick` cần: `best_iteration` (độ phức tạp; đổi tên bằng `complexity_col`), `score_std` (`std_col`) và `n_groups` (`n_groups_col`).

`select` và `pick` cũng chạy trên bảng kết quả từ nguồn khác, miễn là bảng có cột `value` (điểm), cột độ lệch, cột số nhóm, cột độ phức tạp và các cột tham số:

```python
cv = pd.DataFrame(search.cv_results_).rename(columns={"mean_test_score": "value"})
cv["n_groups"] = 5
tuner = StableTuner({"param_max_depth": ("int", 1, 12)}, metric="roc_auc", n_trials=1,
                    std_col="std_test_score", complexity_col="param_max_depth")
tuner.select(cv)
```

## 9. `binary_metrics`

```python
binary_metrics(y, p, top_fraction=0.1) -> dict
# roc_auc, pr_auc, log_loss, brier, precision_top, lift_top
```

`y` là nhãn 0/1, `p` là xác suất dự đoán. `precision_top` là tỉ lệ dương trong `top_fraction` dòng có điểm cao nhất; `lift_top` là `precision_top` chia tỉ lệ dương chung. Giá trị không xác định (ví dụ ROC-AUC khi chỉ có một lớp) là NaN.

## 10. Thông báo lỗi

Mọi lỗi cấu hình hoặc đầu vào là `TunerError`: model không hợp lệ, thiếu cột target hoặc feature, target không phải 0/1, thiếu một lớp, `space` sai, metric đổi trên study cũ, chưa có study để `warm_start_from`.

## 11. Giới hạn

- Chỉ cho phân loại nhị phân, dữ liệu dạng bảng, vừa RAM.
- Package không chia train/val và không dựng feature. Việc tránh dùng thông tin từ tương lai (chia theo thời gian) là trách nhiệm của bạn khi chuẩn bị `train`/`val`.
- Baseline với tham số mặc định chưa có trong package này.
