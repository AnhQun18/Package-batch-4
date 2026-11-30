# Hướng dẫn sử dụng Package EDA & QC (`GUIDE.md`)

Bộ công cụ phân tích khám phá dữ liệu (**EDA**) và kiểm soát chất lượng dữ liệu (**QC**) được thiết kế tinh gọn, trực quan, hỗ trợ phân tích nhanh trên `pandas.DataFrame`.

---

## 1. Cấu trúc Package

```
Package-batch-4/
├── eda/                          # Exploratory Data Analysis
│   ├── plot_category_distribution.py   # Phân phối tần suất cột phân loại (Top K + Other)
│   ├── plot_numeric_distribution.py    # Histogram cột số kèm vạch Mean, Median & Percentiles
│   ├── plot_temporal_distribution.py   # Chuỗi thời gian tổng hợp (resample theo freq, agg)
│   └── __init__.py
├── qc/                           # Data Quality Control
│   ├── plot_missing.py                 # Tỷ lệ giá trị thiếu theo từng cột
│   ├── plot_duplicate.py               # Tỷ lệ trùng lặp theo TẤT CẢ feature hoặc tổ hợp khóa
│   ├── plot_outlier.py                 # Tỷ lệ ngoại lai cột số (IQR, Z-Score, MAD)
│   ├── plot_coverage.py                # Tỷ lệ độ phủ thực thể theo kỳ thời gian
│   ├── _common.py                      # Tiện ích dùng chung: vẽ bar tỷ lệ, kiểm tra tham số
│   └── __init__.py
├── data/                         # Dữ liệu giả lập
│   ├── generate_mock_data.py           # Script sinh dữ liệu kiểm thử đa chiều
│   └── mock_transactions.csv          # File dữ liệu giao dịch mẫu (5,270 dòng x 17 cột)
└── notebooks/                    # Notebook demo
    └── demo_eda_qc.ipynb               # 1 Notebook duy nhất test toàn bộ các hàm
```

---

## 2. Cài đặt & Import

Các gói phụ thuộc chính: `pandas >= 2.0`, `numpy >= 1.24`, `matplotlib >= 3.7`, `seaborn >= 0.13`.

```python
# Import từ thư mục gốc của project
from eda import (
    plot_category_distribution,
    plot_numeric_distribution,
    plot_temporal_distribution,
)
from qc import (
    plot_missing,
    plot_duplicate,
    plot_outlier_rate,
    plot_entity_coverage,
)
```

---

## 3. Package `eda`: Khám phá dữ liệu (EDA)

Mỗi hàm trong `eda` tập trung vào một khía cạnh trực quan hóa phân phối dữ liệu, trả về cặp `(Figure, DataFrame/Series)`.

### 3.1. `plot_category_distribution`
Vẽ biểu đồ thanh ngang (Horizontal Bar Chart) tần suất xuất hiện của các giá trị trong cột phân loại, tự động gộp các nhóm nhỏ vào `Other` và gắn nhãn số lượng kèm phần trăm `%`.

```python
figure, table = plot_category_distribution(
    df,
    column="payment_method",
    top_k=5,                 # Giữ lại top 5 giá trị phổ biến nhất (None = lấy tất cả)
    other_label="Other",     # Tên nhãn gộp phần còn lại (mặc định 'Other')
    figsize=(12, 6)
)
```
- **Đầu vào:** `df` (DataFrame), `column` (tên cột phân loại), `top_k` (int | None).
- **Trả về:**
  - `figure`: Đối tượng `matplotlib.figure.Figure`.
  - `table`: `pd.DataFrame` chứa `['category', 'count', 'percentage']`.

---

### 3.2. `plot_numeric_distribution`
Vẽ biểu đồ Histogram phân phối giá trị của cột số:
- Tự động vẽ đường nét đứt đỏ cho **Mean** và đường xanh lá cho **Median**.
- Tự động vẽ các mốc phân vị **Percentiles** (mặc định $p5$, $p95$).
- Tự động hiển thị hộp text thống kê tóm tắt: $N$, $Mean$, $Std$, $Median$, $IQR$, $Min$, $Max$.

```python
figure, stats = plot_numeric_distribution(
    df,
    column="total_amount",
    bins=35,                       # Số lượng bin histogram
    percentiles=(5, 95),           # Các mốc phân vị cần vẽ vạch (None hoặc tuple rỗng = không vẽ)
    color="steelblue",             # Màu cột histogram
    show_box=True,                 # Bật/tắt hộp thông số thống kê tóm tắt
    figsize=(12, 6)
)
```
- **Đầu vào:** `df`, `column` (cột số), `bins`, `percentiles`. Tự động loại bỏ $\pm\inf$ và `NaN`.
- **Trả về:**
  - `figure`: Đối tượng `Figure`.
  - `stats`: `pd.Series` chứa các chỉ số thống kê (`count`, `mean`, `std`, `median`, `iqr`, `min`, `max`, `p5`, `p95`...).

---

### 3.3. `plot_temporal_distribution`
Vẽ biểu đồ đường chuỗi thời gian thể hiện số lượng bản ghi hoặc tổng giá trị chỉ số tài chính/nghiệp vụ theo các chu kỳ thời gian.

```python
# 1. Đếm số lượng bản ghi theo tuần
figure, series = plot_temporal_distribution(
    df,
    time_column="order_date",
    freq="W"                       # Mã tần suất pandas: 'D' (ngày), 'W' (tuần), 'ME' (tháng)
)

# 2. Tổng hợp doanh thu (tổng total_amount) theo tháng
figure, series = plot_temporal_distribution(
    df,
    time_column="order_date",
    value_column="total_amount",
    freq="ME",
    agg="sum"                      # Phép tổng hợp: 'sum', 'mean', 'median', 'count', 'max'...
)
```
- **Đầu vào:** `df`, `time_column` (cột datetime), `value_column` (cột số cần aggregate, None = đếm dòng), `freq`, `agg`.
- **Trả về:** `(figure, series)` với `series` là `pd.Series` có index là datetime period.

---

## 4. Package `qc`: Kiểm soát chất lượng dữ liệu (Quality Control)

### Quy ước thiết kế chung của các hàm QC:
1. **Chuẩn hóa tỷ lệ:** Mọi tỷ lệ (`missing_rate`, `duplicate_rate`, `outlier_rate`, `coverage`) đều là số thực trong khoảng $[0, 1]$.
2. **Ngưỡng lọc (`min_*`):** `min_missing`, `min_rate` giúp ẩn bớt các cột có tỷ lệ lỗi không đáng kể khỏi cả biểu đồ lẫn bảng số liệu.
3. **Ngưỡng cảnh báo (`threshold`):** Cột/kỳ vi phạm ngưỡng sẽ được **tô đỏ** trên biểu đồ, vẽ thêm vạch đứt nét đỏ làm mốc, và bảng trả về tự động có thêm cột boolean `exceed`.
4. **Hỗ trợ ghép Dashboard (`ax`):** Mọi hàm đều nhận tham số `ax` để bạn có thể ghép các biểu đồ vào chung 1 Figure.
5. **Không làm thay đổi dữ liệu gốc:** Không sửa `df`, không tự tiện gọi `plt.show()`.

---

### 4.1. `plot_missing`
Tính tỷ lệ giá trị khuyết (`NaN`, `None`) của từng cột, vẽ bar nằm ngang sắp xếp theo tỷ lệ giảm dần.

```python
fig, table = plot_missing(
    df,
    cols=None,                     # None = tất cả cột; hoặc truyền list tên cột
    exclude=["internal_token"],    # Bỏ qua một số cột không cần kiểm tra
    min_missing=0.01,              # Chỉ hiện các cột có tỷ lệ thiếu >= 1%
    threshold=0.20                 # Tô đỏ các cột có tỷ lệ thiếu > 20%
)
```
- **Bảng trả về:** `['column', 'n', 'missing', 'missing_rate', 'exceed']`.

---

### 4.2. `plot_duplicate`
Kiểm tra tỷ lệ bản ghi trùng lặp.

> ** Điểm đặc biệt:** Khi chỉ truyền `df` vào (`subset=None`), hàm sẽ **tự động tính tỷ lệ duplicate cho TẤT CẢ CÁC FEATURE (từng cột)** trong DataFrame và sắp xếp giảm dần, thay vì chỉ xuất 1 dòng đơn điệu cho toàn bộ bảng.

```python
# 1. Xuất tỷ lệ trùng lặp của TẤT CẢ các feature (mỗi cột một thanh bar)
fig, table = plot_duplicate(
    df,
    threshold=0.05                 # Tô đỏ các feature có tỷ lệ duplicate > 5%
)

# 2. Kiểm tra trùng toàn bộ dòng
fig, table = plot_duplicate(
    df,
    subset="toàn bộ dòng",          # hoặc subset="all"
    threshold=0.01
)

# 3. So sánh nhiều định nghĩa trùng lặp cùng lúc (truyền dictionary)
dup_definitions = {
    "Toàn bộ dòng": list(df.columns),
    "Mã đơn hàng (order_id)": ["order_id"],
    "Khách + Ngày đặt": ["customer_id", "order_date"],
    "Khách + Địa chỉ": ["customer_id", "shipping_address"],
}
fig, table = plot_duplicate(
    df,
    subset=dup_definitions,
    keep="first",                  # 'first', 'last' hoặc False (False = tính cả bản gốc)
    threshold=0.03
)
```
- **Bảng trả về:** `['feature', 'n_rows', 'n_duplicate', 'duplicate_rate', 'subset', 'exceed']`.

---

### 4.3. `plot_outlier_rate`
Tính tỷ lệ giá trị ngoại lai trên các cột số, tự động lọc bỏ $\pm\inf$, xử lý an toàn cột hằng số ($std=0, MAD=0$).

```python
fig, table = plot_outlier_rate(
    df,
    cols=None,                     # None = tự động chọn mọi cột số (không tính bool)
    method="iqr",                  # Phương pháp: "iqr", "zscore", "mad"
    k=1.5,                         # Hệ số (mặc định: iqr 1.5, zscore 3.0, mad 3.5)
    min_rate=0.001,                # Ẩn các cột có tỷ lệ outlier < 0.1%
    threshold=0.03                 # Tô đỏ các cột có tỷ lệ outlier > 3%
)
```
- **Bảng trả về:** `['column', 'n', 'n_outlier', 'outlier_rate', 'lower', 'upper', 'exceed']`.

---

### 4.4. `plot_entity_coverage`
Theo dõi độ phủ của thực thể (ví dụ: khách hàng `customer_id`) qua các kỳ thời gian (`order_date`):
- `coverage = số entity có mặt trong kỳ / tổng số entity khác nhau của cả bảng`.
- Tự động lấp đầy các kỳ trống giữa min và max bằng giá trị 0 (`fill_gaps`).
- Tô đỏ các kỳ có độ phủ tụt dưới ngưỡng `threshold`.

```python
fig, table = plot_entity_coverage(
    df,
    entity="customer_id",          # Cột định danh đối tượng
    time="order_date",             # Cột thời gian (datetime)
    freq="M",                      # Chu kỳ: 'D' (ngày), 'W' (tuần), 'M' (tháng), 'Q' (quý)...
    threshold=0.30                 # Cảnh báo tô đỏ các kỳ có độ phủ < 30%
)
```
- **Bảng trả về:** `['period', 'n_entity', 'coverage', 'n_rows', 'exceed']`.

---

### 4.5. Ghép Dashboard QC tổng hợp (4 trong 1)
Nhờ tham số `ax`, bạn có thể tạo một báo cáo chất lượng dữ liệu hoàn chỉnh chỉ trong 1 hình duy nhất:

```python
fig, axes = plt.subplots(2, 2, figsize=(16, 11))

# 1. Missing
plot_missing(df, min_missing=0.01, threshold=0.20, ax=axes[0, 0], title="1. Tỷ lệ Missing (Ngưỡng 20%)")

# 2. Duplicate theo khóa chính
plot_duplicate(
    df,
    subset={"Toàn bộ dòng": list(df.columns), "Mã đơn (order_id)": ["order_id"], "Khách + Ngày": ["customer_id", "order_date"]},
    threshold=0.03,
    ax=axes[0, 1],
    title="2. Tỷ lệ Trùng lặp (Ngưỡng 3%)"
)

# 3. Outlier
plot_outlier_rate(df, method="iqr", min_rate=0.001, threshold=0.03, ax=axes[1, 0], title="3. Tỷ lệ Outlier IQR (Ngưỡng 3%)")

# 4. Entity Coverage
plot_entity_coverage(df, entity="customer_id", time="order_date", freq="M", threshold=0.30, ax=axes[1, 1], title="4. Độ phủ khách hàng theo tháng (Ngưỡng 30%)")

fig.suptitle(" BẢNG ĐIỀU KHIỂN CHẤT LƯỢNG DỮ LIỆU TỔNG HỢP (QC OVERVIEW)", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()
```

---

## 5. Package `modeling`: Tối ưu siêu tham số & Đánh giá mô hình nhị phân

Package `modeling` cung cấp công cụ tự động tìm kiếm siêu tham số chú trọng đến **tính ổn định** (`StableTuner`) cho các mô hình Gradient Boosting (LightGBM, XGBoost, CatBoost).

### 5.1. `make_booster_fns`
Tự động tạo bộ đôi hàm `(fit_fn, score_fn)` từ hai DataFrame `train` và `val`:
- Tự động mã hóa biến categorical/string.
- Huấn luyện mô hình trên `train`, dừng sớm (early stopping) trên `val`.
- Tính toán điểm số chính (`metric`) và đo độ lệch chuẩn trên các nhóm thời gian/khu vực (`score_std` qua `group_col`).

```python
from modeling import make_booster_fns, DEFAULT_SPACES, StableTuner, binary_metrics

fit_fn, score_fn = make_booster_fns(
    train_df,
    val_df,
    target_col="is_cancelled",         # Cột mục tiêu (0 và 1)
    model="lightgbm",                  # "lightgbm" | "xgboost" | "catboost"
    exclude_cols=["order_id", "date"], # Cột ID/ngày bỏ qua không đưa vào feature
    group_col="group_month",           # Cột nhóm đo độ ổn định (None = chia ngẫu nhiên n_groups=5)
    metric="roc_auc",                  # Metric tối ưu: "roc_auc", "pr_auc", "log_loss", "brier", "precision_top", "lift_top"
    n_estimators=100,                  # Số cây tối đa
    early_stopping_rounds=15,          # Dừng sớm nếu điểm trên val không cải thiện
    seed=42
)
```

---

### 5.2. `StableTuner`
Thực hiện tìm kiếm Optuna (mặc định sampler="random" hoặc "tpe") trên không gian tham số và chọn ra trial tối ưu nhất:
- `tuner.run(fit_fn, score_fn)`: Chạy tìm kiếm, trả về `DataFrame` danh sách các trial đã xếp hạng.
- `tuner.pick(table)`: Chọn **trial đơn giản nhất (ít cây nhất, fit nhanh nhất) mà điểm vẫn nằm trong khoảng 1 Standard Error của trial điểm cao nhất**, giúp model vừa đạt hiệu năng cao vừa chống overfitting và duy trì độ ổn định.
- `tuner.params_of(trial)`: Trích xuất dictionary các siêu tham số tốt nhất.

```python
# Khởi tạo Tuner với không gian tham số có sẵn (hoặc tùy biến)
tuner = StableTuner(
    space=DEFAULT_SPACES["lightgbm"],
    metric="roc_auc",
    higher_is_better=True,             # False nếu dùng log_loss hoặc brier
    n_trials=20,                       # Số lượt thử nghiệm
    seed=42
)

# Chạy tối ưu hóa
trial_table = tuner.run(fit_fn, score_fn)

# Chọn trial tốt nhất & ổn định nhất
best_trial = tuner.pick(trial_table)
best_params = tuner.params_of(best_trial)
print("Siêu tham số tối ưu:", best_params)
```

---

### 5.3. `binary_metrics`
Tính toán đồng thời bộ chỉ số phân loại nhị phân toàn diện từ nhãn thực tế $y$ và xác suất dự đoán $p$:

```python
metrics = binary_metrics(y=y_val, p=y_prob, top_fraction=0.10)
```
- **Các metric trả về:**
  - `roc_auc`: Khả năng phân biệt giữa 2 lớp.
  - `pr_auc`: Average Precision (rất quan trọng với dữ liệu mất cân bằng).
  - `log_loss`: Mất mát cross-entropy xác suất.
  - `brier`: Sai số bình phương xác suất Brier score loss.
  - `precision_top`: Tỷ lệ chính xác trong top $10\%$ điểm số cao nhất.
  - `lift_top`: Hệ số Lift trong top $10\%$ điểm số cao nhất so với tỷ lệ nền.

---

## 6. Chạy Notebook Demo

Dự án duy trì duy nhất 1 notebook mẫu hoàn chỉnh tích hợp cả 3 package tại:
`notebooks/demo_eda_qc.ipynb`

Để chạy lại toàn bộ notebook bằng dòng lệnh:
```powershell
python scripts/run_all_notebooks.py
```
Hoặc mở trực tiếp file `notebooks/demo_eda_qc.ipynb` trong VS Code / Jupyter Notebook để tương tác trực tiếp.
