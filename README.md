# Package-batch-4

Phân công dự án

- **Hùng** — QC, EDA và Modeling
- **Kiên** — Data Processing và Monitoring model
- **Quân** — Feature Engineering và Feature Selection

Tài liệu này hướng dẫn hai package Python của phần Feature Engineering & Feature Selection:
- `rfm_fe`: tổng hợp dữ liệu giao dịch thành bảng đặc trưng RFM và hành vi theo khách hàng (không rò rỉ dữ liệu theo thời gian, phân vị hay Winsorization).
- `feature_selection`: bộ công cụ chọn lọc và chẩn đoán đặc trưng đa tầng (unsupervised, đa cộng tuyến, supervised 8 phương pháp, chống drift PSI theo thời gian và đồng thuận đa mô hình), tương thích trực tiếp với `sklearn.pipeline.Pipeline`.

> **Slide trình bày hướng dẫn (12 slide dạng Canva / PowerPoint)**: mở file [docs/package_guide.html](docs/package_guide.html) bằng trình duyệt (hỗ trợ phím `←`/`→`, `F` toàn màn hình và in PDF ngang).

## 1. Cài đặt

Chạy ở thư mục chứa `pyproject.toml`. Project yêu cầu Python 3.9 trở lên. Pip sẽ cài NumPy, Pandas và scikit-learn theo phiên bản khai báo.

```bash
python -m pip install -e .
```

```python
from rfm_fe import RFMConfig, RFMFeatureEngineer, engineer_rfm_features
from feature_selection import (
    FeatureSelector,
    SupervisedFeatureSelector,
    DriftFeatureSelector,
    ConsensusFeatureSelector,
    compute_iv,
    compute_vif,
    compute_psi,
    compute_psi_report,
    detect_leakage_candidates,
)
```

---

## 2. Tạo bảng đặc trưng RFM (`rfm_fe`)

### `engineer_rfm_features(df, customer_col="customer_id", date_col="order_date", amount_col="amount", **kwargs)`

Hàm chạy toàn bộ bước học cấu hình từ dữ liệu và tạo đặc trưng. Kết quả là một DataFrame với mỗi dòng ứng với một khách hàng có giao dịch hợp lệ sau tiền xử lý.

Chỉ `df` bắt buộc phải truyền. DataFrame phải có cột mã khách, ngày giao dịch và số tiền theo tên cấu hình. Các cột tùy chọn (`transaction_col`, `category_col`, `quantity_col`, `discount_col`) khi truyền tên phải tồn tại trong `df`. Các tùy chọn dưới đây dùng chung cho `engineer_rfm_features`, `RFMFeatureEngineer` và `RFMConfig`:

| Tham số | Mặc định | Tác dụng |
|---|---|---|
| `df` | Bắt buộc với hàm | DataFrame giao dịch. Với lớp `RFMFeatureEngineer`, truyền vào `fit` hoặc `fit_transform`. |
| `customer_col` | `"customer_id"` | Tên cột định danh khách hàng. |
| `date_col` | `"order_date"` | Tên cột ngày hoặc thời điểm giao dịch. |
| `amount_col` | `"amount"` | Tên cột số tiền giao dịch. |
| `transaction_col` | `None` | Tên cột mã hóa đơn. Khi có giá trị, `frequency` đếm mã hóa đơn phân biệt và bật các thống kê cấp giỏ hàng (`items_per_order_*`, `order_amount_*`). |
| `category_col` | `None` | Tên cột danh mục để tạo số danh mục, tỷ trọng lớn nhất, Shannon entropy, chỉ số tập trung HHI (theo lượt & theo tiền) và tỷ lệ khám phá danh mục mới gần đây. |
| `quantity_col` | `None` | Tên cột số lượng sản phẩm để tính `quantity_sum`, `quantity_mean_per_order` và đơn giá bình quân `avg_unit_price`. |
| `discount_col` | `None` | Tên cột giá trị giảm giá để tính `discount_sum`, `discount_rate_mean` và tỷ lệ đơn dùng khuyến mãi `promo_order_ratio`. |
| `reference_date` | `None` | Mốc chốt dữ liệu (`str` hoặc `pd.Timestamp`). Giao dịch sau mốc bị loại để chống leakage. Khi bỏ qua lúc `fit`, tự lấy `max(date_col) + 1 day`. |
| `windows` | `(30, 90, 180, 365)` | Danh sách cửa sổ nhìn lại (ngày). Ngoài thống kê từng cửa sổ, còn tính so sánh kỳ gần nhất `[0, w0]` với kỳ liền trước `(w0, 2*w0]` và velocity ngắn/dài hạn. |
| `decay_half_lives` | `(30, 90)` | Chu kỳ bán rã (ngày) cho nhóm suy giảm hàm mũ: trọng số $w = 2^{-\text{days\_ago}/h}$. |
| `n_quantiles` | `5` | Số nhóm phân vị để chấm điểm `r_score`, `f_score`, `m_score` (tối thiểu 2). |
| `rfm_weights` | `(1.0, 1.0, 1.0)` | Ba trọng số theo thứ tự `(R, F, M)` để tính `rfm_score_weighted`. |
| `handle_negative_amount` | `"keep"` | `"keep"` giữ tiền âm, `"clip_zero"` đưa về 0, `"drop"` bỏ dòng âm, `"separate"` tách riêng để tạo nhóm hoàn tiền (`refund_count`, `refund_amount_sum`, `refund_rate`, `refund_monetary_ratio`, `net_monetary_sum`, `has_refund`, `refund_count_recent`). |
| `include_windows` | `True` | Tạo số đơn, tổng/trung bình tiền theo cửa sổ, tỷ số kỳ gần nhất vs kỳ liền trước và velocity. |
| `include_decay` | `True` | Tạo `decayed_freq_{h}d`, `decayed_monetary_{h}d`, `decayed_aov_{h}d` mượt theo thời gian. |
| `include_interpurchase` | `True` | Tạo thống kê khoảng cách giữa các lần mua (`ipt_mean/std/min/max/last_days`), độ biến động (`ipt_cv`), burstiness (`ipt_burstiness`) và tỷ số lần gần nhất/trung bình (`ipt_last_to_mean_ratio`). |
| `include_trends` | `True` | Tạo tín hiệu quá hạn so với nhịp mua riêng (`recency_to_ipt_ratio`, `recency_minus_ipt_days`, `recency_ipt_zscore`), xu hướng chi tiêu (`first_order_amount`, `last_order_amount`, `last_to_mean_order_ratio`, `monetary_slope`, `monetary_iqr`) và tỷ trọng gần đây (`freq_share_recent`, `monetary_share_recent`). |
| `include_temporal` | `True` | Tạo hành vi theo lịch (`weekend_purchase_ratio`, `preferred_hour_mean`, `active_months_count`). |
| `include_cyclical_temporal` | `True` | Trong nhóm temporal, bổ sung mã hóa tuần hoàn `sin/cos` cho giờ và thứ, độ tập trung thói quen (`hour_concentration`, `dow_concentration`), `payday_purchase_ratio`, `active_days_nunique`, chuỗi tháng mua liên tiếp dài nhất (`max_consecutive_active_months`) và `active_months_ratio`. |
| `include_basket` | `True` | Tạo đặc trưng cấp giỏ hàng, số lượng và khuyến mãi khi có ít nhất một cột `transaction_col`, `quantity_col`, `discount_col`. |
| `include_ratios` | `True` | Tạo các tỷ lệ RFM (`avg_order_value`, `monetary_cv`, `monetary_range`, `monetary_mean_to_median_ratio`, `max_order_share`, `frequency_per_month`, `monetary_per_month`, `recency_to_tenure_ratio`, `is_repeat_customer`). |
| `include_scores` | `True` | Thêm điểm phân vị `r_score`, `f_score`, `m_score`, `rfm_score_sum`, `rfm_score_weighted`. |
| `include_percentile_ranks` | `True` | Thêm hạng phân vị liên tục trong `[0, 1]` (`r_pct`, `f_pct`, `m_pct`) học từ phân phối train. |
| `include_segment_label` | `False` | Thêm cột chữ `rfm_segment` để đọc phân khúc. |
| `encode_segment` | `False` | Thêm các cột phân khúc one-hot `seg_*`. |
| `clip_quantiles` | `None` | Cặp phân vị `(low_q, high_q)`, ví dụ `(0.01, 0.99)`, để Winsorize (cắt ngoại lai) các cột liên tục theo ngưỡng học từ tập train trước khi log/scale. |
| `log_transform` | `False` | Biến đổi `sign(x) * log1p(|x|)` cho các đặc trưng liên tục lệch phải (tự động bỏ qua cột tỷ lệ, `sin/cos`, điểm số, cờ nhị phân). |
| `scaler` | `None` | Chọn `"standard"`, `"minmax"` hoặc `"robust"`. Bộ chuẩn hóa được học khi `fit`. |
| `fillna_value` | `0.0` | Giá trị điền cho NaN và vô cực còn lại trong các đặc trưng số. |
| `return_customer_col` | `True` | Trả mã khách thành một cột. Đặt `False` để giữ mã khách làm index. |

### Ví dụ chạy nhanh

```python
import pandas as pd
from rfm_fe import engineer_rfm_features

transactions = pd.DataFrame({
    "customer_id": ["A", "A", "A", "B", "B", "C"],
    "invoice_id": ["I1", "I2", "R1", "I3", "I3", "I4"],
    "invoice_date": [
        "2026-10-05 23:10:00", "2026-11-08 00:40:00", "2026-11-09 10:00:00",
        "2026-11-11 14:00:00", "2026-11-11 14:00:00", "2026-11-20 09:00:00",
    ],
    "total_amount": [120, 200, -30, 50, 70, 300],
    "category": ["Books", "Home", "Home", "Books", "Books", "Home"],
    "quantity": [2, 3, 1, 1, 2, 5],
    "discount": [0, 20, 0, 0, 5, 30],
})

features_df = engineer_rfm_features(
    transactions,
    date_col="invoice_date",
    amount_col="total_amount",
    transaction_col="invoice_id",
    category_col="category",
    quantity_col="quantity",
    discount_col="discount",
    reference_date="2026-11-28",
    handle_negative_amount="separate",
    include_segment_label=True,
)

print(features_df[[
    "customer_id", "recency_days", "frequency", "monetary_sum",
    "decayed_monetary_30d", "recency_to_ipt_ratio", "monetary_slope",
    "hour_concentration", "promo_order_ratio", "net_monetary_sum", "rfm_segment",
]])
```

### `RFMFeatureEngineer(**options)` cho train và validation/test (out-of-time)

| Phương thức | Đầu vào và kết quả |
|---|---|
| `fit(df, y=None)` | Học `reference_date_`, `quantile_edges_`, `percentile_refs_`, `clip_bounds_` và `scaler_` từ bảng giao dịch train. |
| `transform(df, reference_date=None)` | Tạo bảng khách hàng từ giao dịch mới bằng đúng tham số đã học. Có thể truyền `reference_date` riêng cho kỳ out-of-time. |
| `fit_transform(df, y=None)` | Chạy `fit` rồi `transform` trên cùng bảng giao dịch. |
| `get_feature_names_out(input_features=None)` | Trả mảng tên đặc trưng đã học. |

---

## 3. Lọc & Chọn đặc trưng đa tầng (`feature_selection`)

Package `feature_selection` được tổ chức theo kiến trúc **4 tầng** tương thích `sklearn.Pipeline`, học quy tắc từ tập train để không rò rỉ dữ liệu:

### 3.1. `FeatureSelector` — Tầng 0 & 1 (Vệ sinh cấu trúc, Quasi-constant, Cụm tương quan & VIF)

`FeatureSelector` nhận DataFrame có cả cột số và cột phân loại:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `exclude` | `()` | Danh sách cột loại theo nghiệp vụ (ID, cột bị cấm, cột phát sinh sau thời điểm dự đoán). |
| `max_missing` | `1.0` | Tỷ lệ thiếu tối đa cho phép trong `[0, 1]`. Cột thiếu toàn bộ luôn bị loại. |
| `max_dominant_ratio` | `None` | Ví dụ `0.99`: loại cột gần hằng số (giá trị phổ biến nhất chiếm từ ngưỡng này trở lên). Dùng được cho cả số và phân loại. |
| `min_variance` | `None` | Ví dụ `1e-5`: loại cột số có phương sai $\le$ ngưỡng. |
| `check_numeric_duplicates` | `True` | Phát hiện thêm các cột số giống hệt nhau dù khác dtype (vd `int64` và `float64`) hoặc lệch nhỏ dưới `1e-12`. |
| `max_correlation` | `None` | Ví dụ `0.90`: gom các cột số tương quan cao thành từng cụm bằng Hierarchical Clustering (`average` linkage trên $1 - |\rho|$) và giữ 1 đại diện mỗi cụm. |
| `correlation_method` | `"spearman"` | `"spearman"` (khuyên dùng cho RFM vì bắt được tương quan đơn điệu phi tuyến) hoặc `"pearson"`. |
| `keep_strategy` | `"first"` | Cách chọn đại diện trong cụm tương quan: `"first"`, `"min_missing"`, `"max_variance"`, hoặc `"target_corr"` (ưu tiên cột tương quan mạnh nhất với `y` khi truyền `y` vào `fit`). |
| `max_vif` | `None` | Ví dụ `10.0`: loại lặp cột số có Variance Inflation Factor vượt ngưỡng (rất hữu ích cho Logistic/Linear Regression). |

Thuộc tính & phương thức hữu ích: `selected_features_`, `dropped_features_`, `correlation_clusters_`, `get_feature_names_out()`, `get_report()`.

### 3.2. `SupervisedFeatureSelector` — Tầng 2 & 3 (Chọn biến có nhãn `y` theo 8 phương pháp)

Hỗ trợ cả `task="classification"` và `task="regression"`, tự xử lý tạm missing và cột phân loại trong lúc chấm điểm mà vẫn giữ nguyên cột gốc khi `transform(X)`:

| `method` | Mô tả & Khi nào nên dùng |
|---|---|
| `"mutual_info"` | Mutual Information (`mutual_info_classif` / `mutual_info_regression`) — bắt được quan hệ **phi tuyến** giữa đặc trưng và mục tiêu. |
| `"mrmr"` | **Minimum Redundancy Maximum Relevance** — chọn tuần tự các biến vừa liên quan mạnh với `y` (MI) vừa ít trùng lặp với các biến đã chọn (Spearman). Rất hợp với bảng RFM. |
| `"univariate_auc"` | ROC-AUC đơn biến (phân loại nhị phân) — nhanh, dễ giải thích. |
| `"iv"` | **Information Value (WoE/IV)** cho phân loại nhị phân — chuẩn đánh giá sức mạnh dự báo trong CRM/Fintech. |
| `"permutation"` | **Out-of-Fold Permutation Importance** trên tập validation nội bộ (`cv` folds) — tránh thiên vị của train Gini importance. |
| `"shadow"` | **Boruta-lite (Shadow Features)** — tạo bản sao xáo trộn ngẫu nhiên làm chuẩn nhiễu qua `n_shadow_runs` lần chạy, tự giữ những feature vượt trội ngưỡng phân vị `shadow_percentile` (mặc định `95.0`) mà không cần đoán số `k`. |
| `"l1"` | Mô hình tuyến tính phạt L1 (`LogisticRegression` L1 / `LassoCV`) trên dữ liệu đã chuẩn hóa nội bộ. |
| `"rfe"` | `RFECV` (Recursive Feature Elimination với Cross-Validation) — tối ưu tập con biến theo CV. |

Các tham số chính khác: `k` (chọn đúng top `k`), `top_fraction` (giữ theo tỷ lệ), `min_score` (ngưỡng điểm), `cv=3`, `n_shadow_runs=5`, `shadow_percentile=95.0`, `leakage_threshold=0.98` (tự động ghi cảnh báo vào `leakage_warnings_`), `estimator=None`, `random_state=42`.  
Phương thức báo cáo: `get_ranking()` trả bảng xếp hạng `rank`, `feature`, `score`, `selected`, `leakage_warning`.

### 3.3. `DriftFeatureSelector` & `ConsensusFeatureSelector` — Tầng 4 (Chống trôi thời gian & Bỏ phiếu đồng thuận)

- **`DriftFeatureSelector(max_psi=0.25, n_bins=10, exclude=(), time_col=None, split_ratio=0.7)`**:
  - Truyền `X_oot` vào `fit(X_train, X_oot=X_oot)` hoặc truyền `time_col` để tự chia theo trục thời gian.
  - Tính **PSI (Population Stability Index)** giữa tập cũ và tập mới, loại bỏ feature bị trôi phân phối mạnh (`PSI > max_psi`). Gọi `get_drift_report()` để xem bảng chi tiết `stable` / `moderate_drift` / `high_drift`.
- **`ConsensusFeatureSelector(task="classification", methods=("mutual_info", "mrmr", "shadow"), k=None, top_fraction=0.5, min_vote_ratio=0.6, cv_folds=1, random_state=42)`**:
  - Chạy đồng thời nhiều phương pháp (và có thể lặp trên `cv_folds`), chỉ giữ những feature đạt tỷ lệ phiếu chọn $\ge$ `min_vote_ratio`. Gọi `get_vote_report()` để xem ma trận bỏ phiếu.

### 3.4. Các hàm chẩn đoán độc lập (`feature_selection.metrics`)

| Hàm | Đầu vào | Đầu ra |
|---|---|---|
| `compute_iv(X, y, n_bins=10)` | `X` (DataFrame), `y` (nhị phân) | DataFrame gồm `feature`, `iv`, `strength` (`useless` → `very_strong_or_suspicious`). |
| `compute_vif(X)` | `X` (DataFrame) | DataFrame gồm `feature`, `vif` cho các cột số, sắp giảm dần. |
| `compute_psi(expected, actual, n_bins=10)` | 2 Series/mảng (train vs OOT) | Giá trị `float` PSI (hỗ trợ cả số và phân loại). |
| `compute_psi_report(X_train, X_oot, n_bins=10)` | 2 DataFrame | DataFrame gồm `feature`, `psi`, `status` (`stable`, `moderate_drift`, `high_drift`). |
| `detect_leakage_candidates(X, y, task="classification", threshold=0.98)` | `X`, `y` | DataFrame gồm `feature`, `metric`, `score`, `is_suspicious` để phát hiện sớm cột nghi ngờ rò rỉ nhãn. |

### Ví dụ Pipeline hoàn chỉnh (RFM → Lọc đa tầng → Mô hình)

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from rfm_fe import RFMFeatureEngineer
from feature_selection import (
    FeatureSelector,
    SupervisedFeatureSelector,
    DriftFeatureSelector,
)

# 1. Tạo bảng đặc trưng không rò rỉ theo mốc train & OOT
rfm = RFMFeatureEngineer(
    date_col="invoice_date",
    amount_col="total_amount",
    transaction_col="invoice_id",
    category_col="category",
    reference_date="2026-08-31",
    handle_negative_amount="separate",
    return_customer_col=False,
)
X_train = rfm.fit_transform(train_transactions)
X_oot = rfm.transform(oot_transactions, reference_date="2026-11-30")

# 2. (Tùy chọn) Loại sớm feature bị trôi phân phối mạnh giữa train và OOT
drift = DriftFeatureSelector(max_psi=0.25)
X_train_stable = drift.fit_transform(X_train, X_oot=X_oot)
X_oot_stable = drift.transform(X_oot)

# 3. Đưa FeatureSelector + SupervisedFeatureSelector vào sklearn Pipeline
pipe = Pipeline([
    ("hygiene_corr", FeatureSelector(
        max_missing=0.95,
        max_dominant_ratio=0.99,
        max_correlation=0.90,
        correlation_method="spearman",
        keep_strategy="target_corr",
    )),
    ("supervised", SupervisedFeatureSelector(
        task="classification",
        method="mrmr",
        k=15,
        leakage_threshold=0.98,
    )),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42)),
])

pipe.fit(X_train_stable, y_train)
preds = pipe.predict_proba(X_oot_stable)[:, 1]
```

Hãy đặt mốc của từng tập phù hợp với thời điểm cần dự đoán. Nếu bỏ mốc khi gọi `transform`, lớp thường dùng lại mốc đã học. Nếu lúc khởi tạo cũng bỏ mốc và toàn bộ giao dịch mới nằm sau mốc đã học, lớp có thể chọn mốc tự động theo dữ liệu mới. Truyền mốc rõ ràng khi cần tái lập một ảnh chụp dữ liệu.

## 4. Gọi trực tiếp các hàm thành phần của `rfm_fe`

Với các hàm tính đặc trưng, `df` là bảng giao dịch đã qua tiền xử lý, `config` là `RFMConfig`, `ref_date` là mốc chốt và `index` thường là `base.index`:

| Module và hàm | Tham số và kết quả |
|---|---|
| `validators.validate_and_prepare(df, config, reference_date=None)` | Kiểm tra cột, chuẩn hóa kiểu dữ liệu (gồm cả `quantity_col`, `discount_col`), lọc theo mốc và trả `(clean_df, ref_date, refund_df)`. |
| `features.compute_base_rfm(df, config, ref_date)` | RFM cơ bản, thống kê tiền và `tenure_days`, `active_span_days`. |
| `features.compute_ratios(base)` | Các tỷ lệ RFM, `monetary_mean_to_median_ratio`, `max_order_share`, `is_repeat_customer`. |
| `features.compute_window_features(df, config, ref_date, index)` | Cửa sổ nhìn lại `windows`, so sánh kỳ gần nhất vs kỳ liền trước (`*_prev_*`, `*_recent_vs_prev_*`) và velocity. |
| `features.compute_decay_features(df, config, ref_date, index)` | Tần suất, tổng tiền và AOV suy giảm theo hàm mũ (`decayed_freq_{h}d`, `decayed_monetary_{h}d`, `decayed_aov_{h}d`). |
| `features.compute_interpurchase_features(df, config, index)` | Thống kê khoảng cách giữa các lần mua (`ipt_*`), `ipt_cv`, `ipt_burstiness`, `ipt_last_to_mean_ratio`. |
| `features.compute_trend_and_overdue_features(df, base_df, config, ref_date, index, ipt_df=None)` | Tín hiệu quá hạn (`recency_to_ipt_ratio`, `recency_minus_ipt_days`, `recency_ipt_zscore`), `monetary_slope`, `monetary_iqr`, `first/last_order_amount`, tỷ trọng hoạt động gần đây. |
| `features.compute_temporal_features(df, config, index, base_df=None)` | Hành vi theo lịch, `hour/dow` sin-cos & độ tập trung, `payday_purchase_ratio`, `active_days_nunique`, `max_consecutive_active_months`, `active_months_ratio`. |
| `features.compute_basket_features(df, config, index)` | Đặc trưng cấp giỏ hàng (`items_per_order_*`, `order_amount_*`), số lượng (`quantity_*`, `avg_unit_price`) và khuyến mãi (`discount_*`, `promo_order_ratio`). |
| `features.compute_category_features(df, config, index, ref_date=None)` | Số danh mục, entropy, HHI theo lượt & theo tiền, và tỷ lệ danh mục mới gần đây (`recent_category_novelty_ratio`). |
| `features.compute_refund_features(refund_df, base_df, config, index, ref_date=None)` | Số lần/tiền hoàn, `refund_rate`, `refund_monetary_ratio`, `net_monetary_sum`, `has_refund`, `refund_count_recent`. |
| `utils.safe_divide(numerator, denominator, fill_value=0.0)` | Chia an toàn theo phần tử, thay NaN/vô cực bằng `fill_value`. |
| `utils.signed_log1p(values)` | Biến đổi giữ dấu `sign(x) * log1p(|x|)`. |
| `utils.fit_quantile_edges` / `utils.apply_quantile_score` | Học ngưỡng phân vị và chấm điểm R, F, M không rò rỉ. |
| `utils.fit_percentile_reference` / `utils.apply_percentile_rank` | Học phân phối sắp xếp từ train và tính hạng phân vị liên tục trong `[0, 1]`. |
| `utils.fit_clip_bounds` / `utils.apply_clip_bounds` | Học ngưỡng Winsorization `(low, high)` từ train và cắt ngoại lai. |
| `utils.assign_rfm_segment(r_score, f_score, m_score, n_quantiles=5)` | Ánh xạ bộ điểm sang nhãn phân khúc kinh doanh. |

`FeatureSelector(*, exclude=(), max_missing=1.0)` nhận DataFrame có tên cột dạng chuỗi và không trùng. Bộ lọc dùng được với bảng số hoặc phân loại và học danh sách cột từ tập train. Có thể dùng trong `sklearn.Pipeline` để mỗi fold học bộ lọc riêng.

## 5. Tài liệu trình bày HTML, Notebook và kiểm thử

- **[Slide hướng dẫn sử dụng (HTML dạng Canva / PPT)](docs/package_guide.html)**: 12 slide trình bày gọn gàng từng nhóm hàm trong `rfm_fe` và `feature_selection`, kèm ví dụ **Input mẫu → Output thực tế** và hiệu ứng chuyển slide mượt.
- **[Khám phá đặc trưng RFM](notebooks/01_rfm_feature_exploration.ipynb)**: trình bày nhóm feature (gồm cả các tính năng nâng cao v0.2.0: decay, trend/overdue, basket, cyclical temporal, Winsorization), cách đối chiếu khách mẫu và gọi các hàm thành phần.
- **[Chia tập và chạy mô hình](notebooks/02_train_test_and_models.ipynb)**: minh họa chia theo khách hàng hoặc thời gian và áp dụng `fit` / `transform`.
- **[Hướng dẫn & Ví dụ `feature_selection`](notebooks/03_feature_selection_guide.ipynb)**: minh họa đầy đủ 4 tầng lọc (`FeatureSelector`, `SupervisedFeatureSelector` với 8 phương pháp, `DriftFeatureSelector`, `ConsensusFeatureSelector`), các hàm chẩn đoán `metrics` và `sklearn.pipeline.Pipeline` hoàn chỉnh.

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
```
