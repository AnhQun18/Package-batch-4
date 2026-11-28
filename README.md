# Package-batch-4

Phân công dự án

- **Hùng** — QC, EDA và Modeling
- **Kiên** — Data Processing và Monitoring model
- **Quân** — Feature Engineering và Feature Selection

Tài liệu này hướng dẫn hai package Python của phần Feature Engineering. `rfm_fe` tổng hợp giao dịch thành đặc trưng RFM theo khách hàng. `feature_selection` lọc cột trên bảng đặc trưng bất kỳ, kể cả bảng có cả cột số và cột phân loại. Khi bổ sung code, hãy cập nhật tài liệu tương ứng và giữ ví dụ dễ đọc.

## 1. Cài đặt

Chạy ở thư mục chứa `pyproject.toml`. Project yêu cầu Python 3.9 trở lên. Pip sẽ cài NumPy, Pandas và scikit-learn theo phiên bản khai báo.

```bash
python -m pip install -e .
```

```python
from rfm_fe import RFMConfig, RFMFeatureEngineer, engineer_rfm_features
from feature_selection import FeatureSelector
```

## 2. Tạo bảng đặc trưng RFM

### `engineer_rfm_features(df, customer_col="customer_id", date_col="order_date", amount_col="amount", **kwargs)`

Hàm chạy toàn bộ bước học cấu hình từ dữ liệu và tạo đặc trưng. Kết quả là một DataFrame với mỗi dòng ứng với một khách hàng có giao dịch hợp lệ sau tiền xử lý. RFM cơ bản gồm số ngày từ lần mua cuối (**Recency**), số lần mua (**Frequency**) và tổng giá trị mua (**Monetary**).

Chỉ `df` bắt buộc phải truyền. DataFrame phải có cột mã khách, ngày giao dịch và số tiền theo tên cấu hình. Nếu truyền `transaction_col` hoặc `category_col`, cột tương ứng cũng phải có trong bảng. Các tùy chọn dưới đây dùng chung cho hàm, lớp `RFMFeatureEngineer` và lớp cấu hình `RFMConfig`.

| Tham số | Mặc định | Tác dụng |
|---|---|---|
| `df` | Bắt buộc với hàm | DataFrame giao dịch. Với lớp, truyền bảng này vào `fit` hoặc `fit_transform`. |
| `customer_col` | `"customer_id"` | Tên cột định danh khách hàng. |
| `date_col` | `"order_date"` | Tên cột ngày hoặc thời điểm giao dịch. |
| `amount_col` | `"amount"` | Tên cột số tiền giao dịch. |
| `transaction_col` | `None` | Tên cột mã hóa đơn. Khi có giá trị, `frequency` đếm mã hóa đơn phân biệt. Khi bỏ qua, `frequency` đếm số dòng. |
| `category_col` | `None` | Tên cột danh mục để tạo số danh mục, tỷ trọng danh mục lớn nhất và entropy. |
| `reference_date` | `None` | Mốc chốt dữ liệu và tính các đặc trưng thời gian. Chấp nhận chuỗi ngày hoặc `pd.Timestamp`. Khi `fit` mà bỏ qua, lấy thời điểm giao dịch hợp lệ mới nhất cộng một ngày. |
| `windows` | `(30, 90, 180, 365)` | Số ngày nhìn lại cho từng cửa sổ, tính từ mốc chốt. |
| `n_quantiles` | `5` | Số nhóm phân vị để chấm điểm R, F, M. Tối thiểu là 2. |
| `rfm_weights` | `(1.0, 1.0, 1.0)` | Ba trọng số theo thứ tự R, F, M để tính điểm có trọng số. |
| `handle_negative_amount` | `"keep"` | `"keep"` giữ tiền âm, `"clip_zero"` đưa tiền âm về 0, `"drop"` bỏ dòng âm, `"separate"` tách dòng âm để tính thêm đặc trưng hoàn tiền. |
| `include_windows` | `True` | Tạo số hóa đơn, số tiền và chỉ số so sánh giữa các cửa sổ thời gian. |
| `include_interpurchase` | `True` | Tạo thống kê khoảng cách giữa các lần mua. |
| `include_temporal` | `True` | Tạo thống kê theo lịch, ví dụ tỷ lệ mua cuối tuần. |
| `include_ratios` | `True` | Tạo các tỷ lệ, ví dụ giá trị trung bình mỗi hóa đơn. |
| `include_scores` | `True` | Thêm điểm R, F, M và điểm tổng hợp. |
| `include_segment_label` | `False` | Thêm cột chữ `rfm_segment` để đọc phân khúc. |
| `encode_segment` | `False` | Thêm các cột phân khúc one-hot `seg_*`. Có thể bật độc lập với cột chữ. |
| `log_transform` | `False` | Biến đổi log giữ dấu cho các đặc trưng liên tục phù hợp. |
| `scaler` | `None` | Có thể chọn `"standard"`, `"minmax"` hoặc `"robust"`. Bộ chuẩn hóa được học khi `fit`. |
| `fillna_value` | `0.0` | Giá trị điền cho NaN và vô cực còn lại trong các đặc trưng số. |
| `return_customer_col` | `True` | Trả mã khách thành một cột. Đặt `False` để giữ mã khách làm index. |

### Ví dụ chạy trong notebook

```python
import pandas as pd
from rfm_fe import engineer_rfm_features

transactions = pd.DataFrame({
    "customer_id": ["A", "A", "A", "B", "C"],
    "invoice_date": ["2026-11-01", "2026-11-08", "2026-11-09", "2026-11-11", "2026-11-20"],
    "total_amount": [120, 80, -30, 50, 300],
    "invoice_id": ["I1", "I2", "R1", "I3", "I4"],
    "category": ["Books", "Home", "Home", "Books", "Home"],
})

features_df = engineer_rfm_features(
    transactions,
    date_col="invoice_date",
    amount_col="total_amount",
    transaction_col="invoice_id",
    category_col="category",
    reference_date="2026-11-28",
    handle_negative_amount="separate",
    include_segment_label=True,
)

print(features_df[["customer_id", "recency_days", "frequency",
                   "monetary_sum", "refund_count", "rfm_segment"]])
```

Chuỗi `"2026-11-28"` biểu diễn 00:00 đầu ngày. Giao dịch sau thời điểm đó bị loại. Nếu dữ liệu có giờ, hãy chọn mốc theo đúng thời điểm dự đoán hoặc thời điểm chốt báo cáo.

### `RFMFeatureEngineer(**options)` cho train và validation/test

| Phương thức | Đầu vào và kết quả |
|---|---|
| `fit(df, y=None)` | Nhận bảng giao dịch train, học mốc thời gian, ngưỡng phân vị, danh sách cột và scaler nếu bật. `y` hỗ trợ chữ ký tương thích scikit-learn. Trả về chính đối tượng. |
| `transform(df, reference_date=None)` | Tạo bảng khách hàng từ giao dịch mới, sử dụng ngưỡng điểm và scaler đã học. `reference_date` có thể ghi đè mốc riêng cho lần gọi đó. |
| `fit_transform(df, y=None)` | Gọi `fit` rồi `transform` trên cùng bảng giao dịch. |
| `get_feature_names_out(input_features=None)` | Trả mảng tên đặc trưng đã học. Thông thường gọi không đối số. |

```python
from rfm_fe import RFMFeatureEngineer
from feature_selection import FeatureSelector

# train_transactions và test_transactions là hai bảng giao dịch đã chia.
rfm = RFMFeatureEngineer(
    date_col="invoice_date",
    amount_col="total_amount",
    transaction_col="invoice_id",
    reference_date="2026-10-31",
    return_customer_col=False,
)

X_train = rfm.fit_transform(train_transactions)
X_test = rfm.transform(test_transactions, reference_date="2026-11-30")

selector = FeatureSelector(max_missing=0.95)
X_train_selected = selector.fit_transform(X_train)
X_test_selected = selector.transform(X_test)
```

Hãy đặt mốc của từng tập phù hợp với thời điểm cần dự đoán. Nếu bỏ mốc khi gọi `transform`, lớp thường dùng lại mốc đã học. Nếu lúc khởi tạo cũng bỏ mốc và toàn bộ giao dịch mới nằm sau mốc đã học, lớp có thể chọn mốc tự động theo dữ liệu mới. Truyền mốc rõ ràng khi cần tái lập một ảnh chụp dữ liệu.

RFM nhận bảng cấp giao dịch và trả bảng cấp khách. Khi huấn luyện mô hình, hãy căn nhãn theo mã khách trong bảng đầu ra trước khi gọi `model.fit`.

## 3. Lọc đặc trưng với `FeatureSelector`

`FeatureSelector(*, exclude=(), max_missing=1.0)` nhận DataFrame có tên cột dạng chuỗi và không trùng. Bộ lọc dùng được với bảng số hoặc phân loại và học danh sách cột từ tập train. Có thể dùng trong `sklearn.Pipeline` để mỗi fold học bộ lọc riêng.

| Tham số tùy chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `exclude` | `()` | Danh sách tên cột cần bỏ theo nghiệp vụ, ví dụ ID, cột bị cấm hoặc cột chỉ xuất hiện sau thời điểm dự đoán. |
| `max_missing` | `1.0` | Tỷ lệ thiếu tối đa cho phép, từ 0 đến 1. Cột bị bỏ nếu tỷ lệ thiếu lớn hơn ngưỡng. Cột thiếu toàn bộ luôn bị bỏ. |

Sau bước loại theo danh sách và kiểm tra missing, bộ lọc bỏ cột hằng và giữ cột xuất hiện trước trong mỗi nhóm cột có cùng kiểu dữ liệu và giá trị. Cột có một giá trị quan sát và một số dòng thiếu vẫn có thể được giữ nếu thỏa ngưỡng missing.

| Phương thức hoặc thuộc tính | Cách dùng |
|---|---|
| `fit(X, y=None)` | Học danh sách cột giữ và lý do loại từ DataFrame train. `y` là tùy chọn và không tham gia lọc. |
| `transform(X)` | Giữ các cột đã học theo thứ tự lúc train và giữ index của bảng đầu vào. Báo lỗi nếu thiếu một cột đã chọn. |
| `fit_transform(X, y=None)` | Học quy tắc và trả ngay bảng train đã lọc. |
| `get_feature_names_out(input_features=None)` | Trả tên các cột được giữ. Nếu truyền `input_features`, danh sách phải khớp với các cột lúc fit. |
| `dropped_features_` | Dictionary ánh xạ cột bị loại sang lý do, ví dụ `excluded`, `all_missing`, `high_missing`, `constant` hoặc `duplicate_of:tên_cột`. |

```python
import pandas as pd
from feature_selection import FeatureSelector

train = pd.DataFrame({
    "account_id": [1, 2, 3, 4],
    "channel": ["web", "store", "web", "store"],
    "amount": [100, 150, 80, 160],
    "amount_copy": [100, 150, 80, 160],
    "currency": ["VND"] * 4,
    "optional_score": [None, None, None, 0.8],
})
test = pd.DataFrame({"account_id": [5], "channel": ["web"], "amount": [120]})

selector = FeatureSelector(exclude=["account_id"], max_missing=0.5)
train_selected = selector.fit_transform(train)
test_selected = selector.transform(test)

print(selector.get_feature_names_out().tolist())  # ['channel', 'amount']
print(selector.dropped_features_)
```

Sau bước lọc, thêm bước điền missing hoặc mã hóa cột phân loại nếu mô hình yêu cầu. Khi chạy CV, đặt `FeatureSelector` trước các bước tiền xử lý mô hình trong cùng pipeline.

## 4. Gọi trực tiếp các hàm thành phần của RFM

Các hàm dưới đây hữu ích khi muốn kiểm tra hoặc tái sử dụng từng phép tính. Với các hàm tính đặc trưng, `df` là bảng giao dịch đã qua tiền xử lý, `config` là `RFMConfig`, `ref_date` là mốc chốt và `index` thường là `base.index` để các bảng khớp cùng tập khách hàng.

| Module và hàm | Tham số và kết quả |
|---|---|
| `validators.validate_and_prepare(df, config, reference_date=None)` | Nhận giao dịch gốc, cấu hình và mốc ghi đè tùy chọn. Kiểm tra cột, chuẩn hóa kiểu dữ liệu, lọc theo mốc và trả `(clean_df, ref_date, refund_df)`. `refund_df` chỉ được tách ở chế độ `"separate"`. |
| `features.compute_base_rfm(df, config, ref_date)` | Trả RFM cơ bản, thống kê tiền và thời gian hoạt động theo khách. |
| `features.compute_ratios(base)` | Nhận bảng RFM cơ bản và trả các tỷ lệ theo khách. |
| `features.compute_window_features(df, config, ref_date, index)` | Dùng cửa sổ trong `config.windows` để tính feature theo mốc `ref_date`. |
| `features.compute_interpurchase_features(df, config, index)` | Tính thống kê khoảng cách giữa các lần mua. |
| `features.compute_temporal_features(df, config, index)` | Tính hành vi mua theo lịch, ví dụ cuối tuần, giờ mua và số tháng hoạt động. |
| `features.compute_category_features(df, config, index)` | Tổng hợp độ đa dạng của cột danh mục. |
| `features.compute_refund_features(refund_df, base_df, config, index)` | Nhận bảng tiền âm và bảng RFM cơ bản để tính số dòng hoàn, tổng tiền hoàn và tỷ lệ hoàn. |
| `utils.safe_divide(numerator, denominator, fill_value=0.0)` | Chia theo phần tử, dùng `fill_value` thay NaN và vô cực. |
| `utils.signed_log1p(values)` | Nhận Series hoặc mảng và biến đổi theo `sign(x) * log1p(abs(x))`. |
| `utils.fit_quantile_edges(series, n_quantiles)` | Học các ngưỡng phân vị bên trong từ một Series số. |
| `utils.apply_quantile_score(series, edges, n_quantiles, reverse=False)` | Chấm điểm bằng ngưỡng đã học. Dùng `reverse=True` cho Recency để số ngày thấp nhận điểm cao. |
| `utils.assign_rfm_segment(r_score, f_score, m_score, n_quantiles=5)` | Nhận ba Series điểm và trả Series nhãn phân khúc. |

```python
from rfm_fe import RFMConfig
from rfm_fe.features import compute_base_rfm
from rfm_fe.validators import validate_and_prepare

config = RFMConfig(date_col="invoice_date", amount_col="total_amount")
clean, cutoff, refunds = validate_and_prepare(transactions, config)
base = compute_base_rfm(clean, config, cutoff)
print(base[["recency_days", "frequency", "monetary_sum"]])
```

## 5. Notebook và kiểm thử

- [Khám phá đặc trưng RFM](notebooks/01_rfm_feature_exploration.ipynb) trình bày nhóm feature, cách đối chiếu khách mẫu và cách gọi các hàm thành phần.
- [Chia tập và chạy mô hình](notebooks/02_train_test_and_models.ipynb) minh họa chia theo khách hàng hoặc thời gian và áp dụng `fit` / `transform`.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```
