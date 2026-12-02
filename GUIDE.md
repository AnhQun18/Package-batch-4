# Hướng dẫn sử dụng Package EDA, QC & Modeling (`GUIDE.md`)

Bộ công cụ khoa học dữ liệu cho dữ liệu bảng (`pandas.DataFrame`), gồm 3 package tinh gọn và nhất quán:
- **`eda`**: Khám phá và trực quan hóa phân phối dữ liệu.
- **`qc`**: Kiểm soát chất lượng dữ liệu (missing, duplicate, outlier, coverage).
- **`modeling`**: Chia tập dữ liệu theo thời gian (`temporal_split`), đảm bảo không rò rỉ dữ liệu tương lai.

---

## 1. Cấu trúc Package

```
Package-batch-4/
├── eda/                          # Exploratory Data Analysis
│   ├── plot_category_distribution.py   # Phân phối tần suất cột phân loại (Top K + Other)
│   ├── plot_numeric_distribution.py    # Histogram cột số kèm vạch Mean, Median & Percentiles
│   ├── plot_binned_distribution.py     # Ghép phân phối cột số thành nhóm theo config (Bar Chart)
│   ├── plot_temporal_distribution.py   # Chuỗi thời gian tổng hợp (resample theo freq, agg)
│   ├── _common.py                      # Kiểm tra đầu vào, chuẩn hóa freq, xử lý ax/title (nội bộ)
│   └── __init__.py
├── qc/                           # Data Quality Control
│   ├── plot_missing.py                 # Tỷ lệ giá trị thiếu theo từng cột
│   ├── plot_duplicate.py               # Tỷ lệ trùng lặp theo TẤT CẢ feature hoặc tổ hợp khóa
│   ├── plot_outlier.py                 # Tỷ lệ ngoại lai cột số (IQR, Z-Score, MAD)
│   ├── plot_coverage.py                # Tỷ lệ độ phủ thực thể theo kỳ thời gian
│   ├── _common.py                      # Tiện ích dùng chung: vẽ bar tỷ lệ, kiểm tra tham số
│   └── __init__.py
├── modeling/                     # Chia dữ liệu & Lựa chọn đặc trưng (Feature Selection)
│   ├── split_dataset.py                # temporal_split, SplitError
│   ├── feature_selection.py            # select_features, FeatureSelectionError
│   └── __init__.py
├── data/                         # Dữ liệu giả lập
│   ├── generate_mock_data.py           # Script sinh dữ liệu kiểm thử đa chiều
│   └── mock_transactions.csv           # File dữ liệu giao dịch mẫu (5,270 dòng x 17 cột)
├── notebooks/                    # Notebook demo
│   └── demo_eda_qc.ipynb               # 1 Notebook duy nhất demo toàn bộ các hàm của 3 package
└── GUIDE.md                      # Tài liệu hướng dẫn duy nhất cho toàn bộ dự án
```

---

## 2. Cài đặt & Import

### Gói phụ thuộc
```powershell
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Import nhanh
```python
from eda import (
    plot_category_distribution,
    plot_numeric_distribution,
    plot_binned_distribution,
    plot_temporal_distribution,
)
from qc import (
    plot_missing,
    plot_duplicate,
    plot_outlier_rate,
    plot_entity_coverage,
)
from modeling import (
    temporal_split,
    SplitError,
    select_features,
    FeatureSelectionError,
)
```

---

## 3. Package `eda`: Khám phá dữ liệu (EDA)

Mỗi hàm trong `eda` tập trung vào một khía cạnh trực quan hóa phân phối dữ liệu, trả về cặp `(Figure, DataFrame/Series)`.

**Quy ước chung (giống `qc`):**
- Đầu vào sai (cột không tồn tại, cột không đúng kiểu, `bins`/`percentiles`/`top_k`/`freq` không hợp lệ) đều ném `DatasetError` (là `ValueError`) với thông báo rõ ràng.
- Mọi hàm nhận `ax=` (vẽ vào Axes có sẵn, khi đó không dùng `figsize`) và `title=` (`None` = tự động, `""` = không tiêu đề) qua `**params`.
- Không sửa `df` gốc, không tự gọi `plt.show()`.

### 3.1. `plot_category_distribution`
Vẽ biểu đồ thanh ngang (Horizontal Bar Chart) tần suất xuất hiện của các giá trị trong cột phân loại, tự động gộp các nhóm nhỏ vào `Other` và gắn nhãn số lượng kèm phần trăm `%`.

```python
figure, table = plot_category_distribution(
    df,
    column="payment_method",
    top_k=5,                 # Giữ lại top 5 giá trị phổ biến nhất (số nguyên >= 1; None = lấy tất cả)
    other_label="Other",     # Tên nhãn gộp phần còn lại (mặc định 'Other')
    dropna=True,             # True: bỏ giá trị thiếu; False: hiện thành category 'nan'
    figsize=(12, 6),
)
```
- **Lưu ý:** với `dropna=True`, phần trăm tính trên số dòng không thiếu; với `dropna=False`, tính trên tổng số dòng.
- **Trả về:** `(figure, table)` với `table` gồm `['category', 'count', 'percentage']`.

---

### 3.2. `plot_numeric_distribution`
Vẽ biểu đồ Histogram phân phối giá trị của cột số:
- Tự động vẽ đường nét đứt đỏ cho **Mean** và đường xanh lá cho **Median**.
- Tự động vẽ các mốc phân vị **Percentiles** (mặc định `p5`, `p95`).
- Tự động hiển thị hộp text thống kê tóm tắt: `N`, `Mean`, `Std`, `Median`, `IQR`, `Min`, `Max`.

```python
figure, stats = plot_numeric_distribution(
    df,
    column="total_amount",
    bins=35,                 # Số lượng bin histogram (>= 1)
    percentiles=(5, 95),     # Các mốc phân vị cần vẽ vạch (None hoặc () = không vẽ)
    color="steelblue",       # Màu cột histogram
    show_box=True,           # Bật/tắt hộp thông số thống kê tóm tắt
    figsize=(12, 6),
)
```
- **Đầu vào:** cột số (không nhận bool/chuỗi). Tự động loại bỏ `±inf` và `NaN`; cột không có giá trị hữu hạn nào ném `DatasetError`.
- **Trả về:** `(figure, stats)` với `stats` là `pd.Series` chứa `count`, `mean`, `std`, `median`, `iqr`, `min`, `max`, `p5`, `p95`...

---

### 3.3. `plot_binned_distribution`
Ghép phân phối của cột số thành các nhóm theo config và vẽ biểu đồ cột (**Bar Chart**) kèm số lượng và tỷ lệ `%`.

Hỗ trợ 3 cách cấu hình `bins`:
1. **`dict` ánh xạ `{tên_nhóm: (low, high)}`** (`None` = vô cực): dễ đọc, linh hoạt nhất.
2. **`list` các mốc cắt tăng ngặt** kèm `labels` tùy chọn (nếu không truyền `labels`, tự sinh nhãn khoảng đẹp).
3. **`int` số lượng nhóm**: chia đều độ rộng (`strategy="uniform"`) hoặc chia đều tần suất (`strategy="quantile"`).

```python
# 1. Config nhóm bằng dict {tên_nhóm: (low, high)}
age_config = {
    "Dưới 25": (None, 25),
    "25 - 35": (25, 35),
    "36 - 50": (35, 50),
    "Trên 50": (50, None),
}
figure, table = plot_binned_distribution(
    df,
    column="customer_age",
    bins=age_config,
    dropna=False,              # False: thêm nhóm 'Missing' cho giá trị thiếu
    orientation="vertical",    # "vertical" (bar đứng) hoặc "horizontal" (bar ngang)
)

# 2. Config bằng list mốc cắt + nhãn tùy chỉnh
figure, table = plot_binned_distribution(
    df,
    column="total_amount",
    bins=[0, 100_000, 300_000, 600_000, float("inf")],
    labels=["< 100k", "100k - 300k", "300k - 600k", "> 600k"],
    orientation="horizontal",
)

# 3. Chia tự động theo phân vị (quantile) thành 4 nhóm bằng nhau về số lượng
figure, table = plot_binned_distribution(
    df,
    column="total_amount",
    bins=4,
    strategy="quantile",
    labels=["Q1 (Thấp)", "Q2", "Q3", "Q4 (Cao)"],
)
```
- **Trả về:** `(figure, table)` với `table` gồm `['group', 'count', 'percentage']` giữ nguyên đúng thứ tự nhóm theo config.

---

### 3.4. `plot_temporal_distribution`
Vẽ biểu đồ đường chuỗi thời gian thể hiện số lượng bản ghi hoặc tổng hợp chỉ số theo các chu kỳ thời gian.

```python
# 1. Đếm số lượng bản ghi theo tuần
figure, series = plot_temporal_distribution(
    df,
    time_column="order_date",
    freq="W",                # Mã tần suất pandas: 'D', 'W', 'M'/'ME', 'Q'/'QE'
)

# 2. Tổng hợp doanh thu (tổng total_amount) theo tháng
figure, series = plot_temporal_distribution(
    df,
    time_column="order_date",
    value_column="total_amount",
    freq="ME",
    agg="sum",               # Phép tổng hợp: 'sum', 'mean', 'median', 'count', 'max'...
)
```
- **`freq`:** chấp nhận cả mã cũ (`'M'`, `'Q'`, `'Y'`) lẫn mã mới (`'ME'`, `'QE'`, `'YE'`); hàm tự chuyển đổi tương thích trên mọi phiên bản pandas. Dòng có thời gian thiếu bị bỏ.
- **Trả về:** `(figure, series)` với `series` là `pd.Series` có index là datetime period.

---

## 4. Package `qc`: Kiểm soát chất lượng dữ liệu (Quality Control)

### Quy ước thiết kế chung của các hàm QC:
1. **Chuẩn hóa tỷ lệ:** Mọi tỷ lệ (`missing_rate`, `duplicate_rate`, `outlier_rate`, `coverage`) đều là số thực trong khoảng `[0, 1]`.
2. **Ngưỡng lọc (`min_*`):** `min_missing`, `min_rate` giúp ẩn bớt các cột có tỷ lệ lỗi không đáng kể khỏi cả biểu đồ lẫn bảng số liệu.
3. **Ngưỡng cảnh báo (`threshold`):** Cột/kỳ vi phạm ngưỡng sẽ được **tô đỏ** trên biểu đồ, vẽ thêm vạch đứt nét đỏ làm mốc, và bảng trả về tự động có thêm cột boolean `exceed`.
4. **Hỗ trợ ghép Dashboard (`ax`):** Mọi hàm đều nhận tham số `ax` để ghép nhiều biểu đồ vào chung 1 Figure.
5. **Không làm thay đổi dữ liệu gốc:** Không sửa `df`, không tự gọi `plt.show()`.

---

### 4.1. `plot_missing`
Tính tỷ lệ giá trị khuyết (`NaN`, `None`) của từng cột, vẽ bar nằm ngang sắp xếp theo tỷ lệ giảm dần.

```python
fig, table = plot_missing(
    df,
    cols=None,                     # None = tất cả cột; hoặc truyền list tên cột
    exclude=["internal_token"],    # Bỏ qua một số cột không cần kiểm tra
    min_missing=0.01,              # Chỉ hiện các cột có tỷ lệ thiếu >= 1%
    threshold=0.20,                # Tô đỏ các cột có tỷ lệ thiếu > 20%
)
```
- **Bảng trả về:** `['column', 'n', 'missing', 'missing_rate', 'exceed']`.

---

### 4.2. `plot_duplicate`
Kiểm tra tỷ lệ bản ghi trùng lặp.

> **Điểm đặc biệt:** Khi chỉ truyền `df` vào (`subset=None`), hàm **tự động tính tỷ lệ duplicate cho TẤT CẢ CÁC FEATURE (từng cột)** trong DataFrame và sắp xếp giảm dần, thay vì chỉ xuất 1 dòng cho toàn bộ bảng.

```python
# 1. Xuất tỷ lệ trùng lặp của TẤT CẢ các feature (mỗi cột một thanh bar)
fig, table = plot_duplicate(
    df,
    threshold=0.05,                # Tô đỏ các feature có tỷ lệ duplicate > 5%
)

# 2. Kiểm tra trùng toàn bộ dòng
fig, table = plot_duplicate(
    df,
    subset="toàn bộ dòng",         # hoặc subset="all"
    threshold=0.01,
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
    threshold=0.03,
)
```
- **Bảng trả về:** `['feature', 'n_rows', 'n_duplicate', 'duplicate_rate', 'subset', 'exceed']`.

---

### 4.3. `plot_outlier_rate`
Tính tỷ lệ giá trị ngoại lai trên các cột số, tự động lọc bỏ `±inf`, xử lý an toàn cột hằng số (`std=0`, `MAD=0`).

```python
fig, table = plot_outlier_rate(
    df,
    cols=None,                     # None = tự động chọn mọi cột số (không tính bool)
    method="iqr",                  # Phương pháp: "iqr", "zscore", "mad"
    k=1.5,                         # Hệ số (mặc định: iqr 1.5, zscore 3.0, mad 3.5)
    min_rate=0.001,                # Ẩn các cột có tỷ lệ outlier < 0.1%
    threshold=0.03,                # Tô đỏ các cột có tỷ lệ outlier > 3%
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
    freq="M",                      # Chu kỳ: 'D', 'W', 'M', 'Q'...
    threshold=0.30,                # Cảnh báo tô đỏ các kỳ có độ phủ < 30%
)
```
- **Bảng trả về:** `['period', 'n_entity', 'coverage', 'n_rows', 'exceed']`.

---

### 4.5. Ghép Dashboard QC tổng hợp (4 trong 1)
```python
fig, axes = plt.subplots(2, 2, figsize=(16, 11))

plot_missing(df, min_missing=0.01, threshold=0.20, ax=axes[0, 0], title="1. Tỷ lệ Missing (Ngưỡng 20%)")
plot_duplicate(
    df,
    subset={"Toàn bộ dòng": list(df.columns), "Mã đơn (order_id)": ["order_id"], "Khách + Ngày": ["customer_id", "order_date"]},
    threshold=0.03,
    ax=axes[0, 1],
    title="2. Tỷ lệ Trùng lặp (Ngưỡng 3%)",
)
plot_outlier_rate(df, method="iqr", min_rate=0.001, threshold=0.03, ax=axes[1, 0], title="3. Tỷ lệ Outlier IQR (Ngưỡng 3%)")
plot_entity_coverage(df, entity="customer_id", time="order_date", freq="M", threshold=0.30, ax=axes[1, 1], title="4. Độ phủ khách hàng theo tháng (Ngưỡng 30%)")

fig.suptitle("BẢNG ĐIỀU KHIỂN CHẤT LƯỢNG DỮ LIỆU TỔNG HỢP (QC OVERVIEW)", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
plt.show()
```

---

## 5. Package `modeling`: Chia dữ liệu theo thời gian

### 5.1. `temporal_split`
Hàm độc lập với dataset (`modeling/split_dataset.py`), chia bảng thành các phần liên tiếp theo cột thời gian (`time_col`), đảm bảo cửa sổ nhãn không rò từ quá khứ sang tập sau.

```python
from modeling import temporal_split, SplitError

parts = temporal_split(
    df,
    time_col="order_date",
    boundaries=[pd.Timestamp("2024-12-31"), pd.Timestamp("2025-03-31")],
    names=("train", "val", "test"),     # len(names) == len(boundaries) + 1
    gap=0,                              # độ dài cửa sổ nhãn (vd pd.Timedelta(days=7)); 0 = không kiểm tra
    split_col="split",                  # cột ghi tên phần vào mỗi dòng
)
train_df, val_df, test_df = parts["train"], parts["val"], parts["test"]
```

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `frame` | bắt buộc | `pd.DataFrame` đầu vào (không bị sửa đổi) |
| `time_col` | bắt buộc | Cột thời gian dạng số hoặc `datetime` (không nhận `bool`/chuỗi, không chứa `NaN`) |
| `boundaries` | bắt buộc | Chuỗi các mốc thời gian tăng ngặt (`len(names) == len(boundaries) + 1`) |
| `names` | `("train", "val", "test")` | Tên các tập kết quả, không trùng nhau |
| `gap` | `0` | Độ dài cửa sổ nhãn; với `datetime` truyền `pd.Timedelta` (vd `pd.Timedelta(days=14)`), với số truyền int/float |
| `split_col` | `"split"` | Tên cột mới gắn nhãn phần tương ứng vào từng DataFrame con |

- **Quy tắc chia khoảng:** phần `i` chứa `(boundaries[i-1], boundaries[i]]` (mốc đóng bên phải); phần đầu là `<= boundaries[0]`, phần cuối là `> boundaries[-1]`.
- **Kiểm tra chống rò rỉ nhãn (`gap`):** nếu `max(phần_i) + gap > min(phần_{i+1})`, hàm ném `SplitError`. Muốn dùng `gap`, cần chừa khoảng trống thời gian giữa các phần.
- **`SplitError` (`ValueError`) được ném khi:** thiếu cột thời gian; cột thời gian sai kiểu hoặc có giá trị thiếu; `split_col` đã tồn tại trong bảng; `names` trùng hoặc sai độ dài; `boundaries` không tăng ngặt; mốc không so sánh được với cột (ví dụ lệch timezone); có phần rỗng.
- **Trả về:** `dict[str, pd.DataFrame]` theo thứ tự thời gian, mỗi phần đã `reset_index(drop=True)` và có thêm cột `split_col`. Không sửa `df` gốc.

---

### 5.2. `select_features`: Ma trận tương quan, loại biến trùng lặp & Top Feature Importance
Hàm tự động thực hiện 3 bước chọn lọc đặc trưng (`modeling/feature_selection.py`):
1. **Loại bỏ biến hằng số & biến trùng lặp hoàn toàn** (hai cột có giá trị giống hệt nhau trên mọi dòng).
2. **Tính ma trận tương quan** (`pearson`, `spearman` hoặc `kendall`) giữa các biến số và loại bỏ biến đa cộng tuyến có `|corr| >= corr_threshold` (khi 2 biến tương quan cao, ưu tiên giữ biến có tương quan mạnh hơn với `target_col`).
3. **Đo Feature Importance** bằng RandomForest (tự động nhận diện `classification` hoặc `regression`) và cắt lấy **Top `top_fraction`** (ví dụ `0.10`–`0.20` tương ứng Top 10%–20%) biến quan trọng nhất.

```python
from modeling import select_features, FeatureSelectionError

res = select_features(
    df,
    target_col="is_cancelled",
    exclude_cols=["order_id", "customer_id", "order_date", "order_status"],
    corr_threshold=0.90,         # Ngưỡng |corr| loại biến đa cộng tuyến (mặc định 0.90)
    corr_method="pearson",       # "pearson" | "spearman" | "kendall"
    top_fraction=0.20,           # Cắt Top 20% biến (hoặc 0.10 cho Top 10%)
    min_features=1,              # Số biến tối thiểu luôn giữ lại
    task="auto",                 # "auto" | "classification" | "regression"
    n_estimators=100,
    random_state=42,
)

selected = res["selected_features"]          # List tên các biến được chọn
corr_matrix = res["corr_matrix"]             # DataFrame ma trận tương quan
importance_tbl = res["importance_table"]     # Bảng feature, importance, rank, cumulative_importance, selected
dropped_dups = res["dropped_duplicates"]     # DataFrame biến trùng lặp bị loại
dropped_corr = res["dropped_correlated"]     # DataFrame biến tương quan cao bị loại
summary = res["summary"]                     # Thống kê số lượng biến qua từng bước
```

---

## 6. Chạy Notebook Demo

Dự án duy trì duy nhất 1 notebook mẫu hoàn chỉnh tích hợp toàn bộ hàm của cả 3 package (`eda`, `qc`, `modeling`) tại:
`notebooks/demo_eda_qc.ipynb`

Để chạy lại toàn bộ notebook bằng dòng lệnh:
```powershell
python scripts/run_all_notebooks.py
```
Hoặc mở trực tiếp file `notebooks/demo_eda_qc.ipynb` trong VS Code / Jupyter Notebook để tương tác trực tiếp.
