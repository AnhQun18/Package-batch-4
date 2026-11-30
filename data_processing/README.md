# data_processing (Kiên): Data Preprocessing

Package tiền xử lý dữ liệu dạng bảng dùng chung cho cả nhóm. Package **không viết lại thuật toán**: nó bọc quanh scikit-learn / pandas để cả nhóm dùng **một chuẩn chung**, để lúc train và lúc chạy thật **dùng đúng cùng một logic**, và có test cho từng bước.

```python
import data_processing as dp

pre = dp.Preprocessor(config)            # hoặc dp.Preprocessor.from_yaml("config.yaml")
X_train = pre.fit_transform(train)       # học trên train
X_test = pre.transform(test)             # áp dụng y nguyên cho test / dữ liệu thật
pre.save("preprocessor.joblib")          # 1 file chứa mọi thứ đã học, cho Modelling / Inference

pre = dp.Preprocessor.load("preprocessor.joblib")
X_new = pre.transform(new_batch)
```

## Cài đặt

```bash
pip install -e .                 # trong thư mục repo, để sửa code là dùng được ngay
pip install -e ".[dev]"          # kèm pytest để chạy test
pip install "git+https://github.com/AnhQun18/Package-batch-4.git@kien"   # cài từ Git, không cần clone
```

## Ví dụ

| Notebook | Nội dung |
|---|---|
| [examples/tours_example.ipynb](../examples/tours_example.ipynb) | **Dữ liệu thật** lấy từ Wikipedia ([examples/data/tours.csv](../examples/data/tours.csv)): số có chú thích `[b]`, ô trống mang nghĩa riêng, cột có quá nhiều giá trị khác nhau; chỉnh config cho riêng bộ dữ liệu |
| [examples/retail_example.ipynb](../examples/retail_example.ipynb) | **Dữ liệu thật**, 12.575 giao dịch bán lẻ ([examples/data/retail_store_sales.csv](../examples/data/retail_store_sales.csv)): thiếu dữ liệu có quy luật, khôi phục bằng luật nghiệp vụ trước khi điền chung; chia train / test theo thời gian; giá trị lạ và lỗi schema khi chạy thật |
| [examples/cafe_example.ipynb](../examples/cafe_example.ipynb) | **Dữ liệu thật**, 10.000 giao dịch quán cà phê ([examples/data/dirty_cafe_sales.csv](../examples/data/dirty_cafe_sales.csv)): token giữ chỗ `"ERROR"` / `"UNKNOWN"` qua `missing_tokens`, khôi phục từ bảng giá |
| [examples/employee_example.ipynb](../examples/employee_example.ipynb) | **Dữ liệu thật**, 1.020 hồ sơ nhân viên ([examples/data/Messy_Employee_dataset.csv](../examples/data/Messy_Employee_dataset.csv)): bỏ PII, tách cột gộp, ngày kiểu Mỹ `dayfirst=False`, mã hóa có thứ tự |
| [examples/restaurant_example.ipynb](../examples/restaurant_example.ipynb) | **Dữ liệu thật**, 17.534 đơn nhà hàng ([examples/data/restaurant_sales_data.csv](../examples/data/restaurant_sales_data.csv)): trùng nội dung khác mã đơn, khôi phục món khi không mơ hồ, `exclude` mã khách hàng |
| [examples/verbo_example.ipynb](../examples/verbo_example.ipynb) | **Dữ liệu thật**, 22.000 đặt phòng ([examples/data/verbo_data.csv](../examples/data/verbo_data.csv)): bỏ trùng cả mã, `CategoryMerger`, chuẩn hóa boolean, 2 cột ngày ngược quy ước, số bẩn & giá trị ngoài miền |

## Mục lục

- [Cài đặt](#cài-đặt)
- [Ví dụ](#ví-dụ)
- [Phạm vi](#phạm-vi)
- [Các bước và thứ tự chạy](#các-bước-và-thứ-tự-chạy)
- [Config](#config)
- [Tham số từng bước](#tham-số-từng-bước)
- [Ba lỗi khi chạy thật đã được chặn sẵn](#ba-lỗi-khi-chạy-thật-đã-được-chặn-sẵn)
- [Dùng từng transformer, cắm vào sklearn Pipeline](#dùng-từng-transformer-cắm-vào-sklearn-pipeline)
- [Loại cột](#loại-cột)
- [Hàm tiện ích](#hàm-tiện-ích)
- [Chạy test](#chạy-test)

---

## Phạm vi

| Thuộc Preprocessing (package này) | Không thuộc Preprocessing |
|---|---|
| Chuẩn hóa tên cột, làm sạch chữ | Tạo biến nghiệp vụ mới, tách ngày thành thứ / tháng → **Feature Engineering (Quân)** |
| Ép kiểu: chữ → số, chữ → ngày | Xóa cột theo correlation / SHAP / IV → **Feature Selection** |
| Điền missing | Vẽ biểu đồ, kiểm tra chất lượng dữ liệu → **QC & EDA (Hùng)** |
| Cắt outlier | |
| Mã hóa biến category | |
| Scale / biến đổi phân phối | |

Hai việc làm **trước khi** đưa vào `Preprocessor`, bằng pandas:
- **Xóa dòng trùng:** `df.drop_duplicates(...)`. Transformer của sklearn không được thêm hay bớt dòng, vì sẽ lệch với `y`.
- **Tách target:** `X = df.drop(columns="target")`, `y = df["target"]`.

Cột ngày giờ được ép kiểu nhưng **giữ nguyên dạng datetime** ở đầu ra; tách thành feature (thứ, tháng, …) là việc của Feature Engineering.

---

## Các bước và thứ tự chạy

Các bước luôn chạy theo **đúng thứ tự dưới đây**, dù trong config ghi theo thứ tự nào.

| # | Khóa config | Transformer | Làm gì | Mặc định |
|---|---|---|---|---|
| 1 | `clean_names` | `ColumnNameCleaner` | `"Giá ($)"` → `gia`, `"totalPrice"` → `total_price` | bật |
| 2 | `clean_text` | `TextCleaner` | Bỏ khoảng trắng thừa, chuẩn Unicode tiếng Việt; `"N/A"`, `"null"`, `"-"`, `""` → NaN | bật |
| 3 | `cast_types` | `TypeCaster` | Tự tìm cột chữ thực chất là số / ngày rồi chuyển: `"1,200"` → 1200, `"(50)"` → -50, `"$229,100,000[b]"` → 229100000 | bật |
| 4 | `merge_categories` | `CategoryMerger` | Gộp biến thể: `"HN"`, `"ha noi"` → `"Hà Nội"` | tắt (cần khai báo mapping) |
| 5 | `impute` | `MissingImputer` | Điền missing: cột số median, cột category `"UNKNOWN"` | bật |
| 6 | `outliers` | `OutlierClipper` | Cắt outlier theo IQR | tắt (tùy bài toán) |
| 7 | `encode` | `CategoryEncoder` | One-hot cột category (cột quá nhiều giá trị khác nhau tự dùng frequency) | bật |
| 8 | `scale` | `NumericScaler` | StandardScaler cột số | tắt (mô hình cây không cần) |

**Bộ mặc định** (`dp.Preprocessor()` không truyền config) chỉ làm những gì mọi mô hình đều cần. Theo mặc định, các bước **không đụng tới** cột `id` (mã đơn, mã khách hàng) và cột `text` (ghi chú dài); xem [Loại cột](#loại-cột).

---

## Config

Config là dict, hoặc file YAML cùng cấu trúc (nạp bằng `dp.Preprocessor.from_yaml("config.yaml")`). Khóa nào không ghi thì dùng mặc định.

```python
config = {
    "exclude": ["ma_kh"],                       # cột không bao giờ bị đụng tới (ID, ...)
    "cast_types": {"vietnamese_numbers": True}, # số viết kiểu "1.234,5"
    "merge_categories": {"mapping": {"thanh_pho": {"Hà Nội": ["HN"], "TP.HCM": ["HCM", "Sài Gòn"]}}},
    "impute": {"add_indicator": True},          # thêm cột cờ <tên>_was_missing
    "outliers": True,                           # bật với tham số mặc định
    "encode": {"method": "onehot", "max_categories": 20},
    "scale": {"method": "robust"},
}
```

Cùng config đó dạng YAML:

```yaml
exclude: [ma_kh]
cast_types: {vietnamese_numbers: true}
merge_categories:
  mapping:
    thanh_pho: {"Hà Nội": [HN], "TP.HCM": [HCM, "Sài Gòn"]}
impute: {add_indicator: true}
outliers: true
encode: {method: onehot, max_categories: 20}
scale: {method: robust}
```

| Giá trị của một bước | Ý nghĩa |
|---|---|
| `True` | Bật, dùng tham số mặc định |
| `False` | Tắt |
| `{...}` | Bật, với các tham số trong dict (xem bảng tham số bên dưới) |

- `exclude` áp dụng cho mọi bước. Mọi **tên cột trong config là tên sau bước `clean_names`** (vd `ma_kh`, không phải `"Mã KH"`).
- Ghi sai tên bước hoặc tên tham số → báo `ValueError` liệt kê tên hợp lệ.

---

## Tham số từng bước

Hai tham số chung của các bước 2, 5, 6, 7, 8:

| Tham số | Giải thích |
|---|---|
| `columns` | Cột cần xử lý: tên cột, tên loại cột (`"numeric"`, `"categorical"`, …), hoặc danh sách trộn cả hai. Bỏ trống = bước tự chọn theo loại (ghi trong từng bảng). |
| `exclude` | Cột không đụng tới. |

### 1. `clean_names` (`ColumnNameCleaner`)

| Tham số | Mặc định | Giải thích |
|---|---|---|
| `remove_accents` | `True` | Bỏ dấu tiếng Việt trong tên cột. |

### 2. `clean_text` (`TextCleaner`)

| Tham số | Mặc định | Giải thích |
|---|---|---|
| `columns` | mọi cột chữ | |
| `missing_tokens` | `"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "#n/a", "missing"` | Chuỗi được coi là thiếu dữ liệu (không phân biệt hoa thường). |

### 3. `cast_types` (`TypeCaster`)

| Tham số | Mặc định | Giải thích |
|---|---|---|
| `numeric` | `"auto"` | `"auto"` = tự tìm cột chữ thực chất là số (≥ 95% giá trị đọc được; mã có số 0 đầu như `"007"` giữ là chữ). Hoặc danh sách cột, hoặc `None` để tắt. |
| `dates` | `"auto"` | Như trên cho cột ngày (≥ 80% giá trị đọc được). |
| `vietnamese_numbers` | `False` | `True` nếu số viết kiểu `"1.234,5"`. |
| `dayfirst` | `True` | Ngày viết ngày/tháng/năm. `False` cho kiểu Mỹ tháng/ngày/năm. |

Cột nào là số / ngày được **quyết định trên train** và giữ nguyên khi transform, kể cả khi batch mới toàn giá trị lỗi.

Khi đọc số, chú thích kiểu dữ liệu lấy từ web / Wikipedia luôn được bỏ: `"[4]"`, `"[b]"`, `"†"`, `"‡"`, `"*"`.

### 4. `merge_categories` (`CategoryMerger`)

| Tham số | Mặc định | Giải thích |
|---|---|---|
| `mapping` | | `{tên_cột: {tên_chuẩn: [biến thể]}}`. So khớp không phân biệt hoa thường, dấu, khoảng trắng. |
| `others` | `None` | Giá trị thay cho những gì không khớp (vd `"Khác"`). `None` = giữ nguyên. |

### 5. `impute` (`MissingImputer`)

| Tham số | Mặc định | Giải thích |
|---|---|---|
| `columns` | loại `numeric`, `categorical`, `boolean` | Không đụng cột id, text, ngày giờ. |
| `numeric` | `"median"` | Cột số: `"median"`, `"mean"`, `"zero"`. |
| `categorical` | `"constant"` | Cột category: `"constant"` (điền `fill_value`) hoặc `"most_frequent"`. Cột boolean luôn điền theo mode. |
| `fill_value` | `"UNKNOWN"` | Giá trị điền khi `categorical="constant"`. |
| `add_indicator` | `False` | Thêm cột `<tên>_was_missing` (0/1) cho các cột có ô thiếu trong train. |

### 6. `outliers` (`OutlierClipper`)

| Tham số | Mặc định | Giải thích |
|---|---|---|
| `columns` | loại `numeric` có hơn 2 giá trị khác nhau | Không đụng cột id, cột 0/1. |
| `method` | `"iqr"` | `"iqr"`: [Q1 − k·IQR, Q3 + k·IQR]. `"zscore"`: mean ± k·std. `"percentile"`: cắt k phần đuôi mỗi bên. |
| `factor` | theo method | k: iqr 1.5, zscore 3, percentile 0.01. |

### 7. `encode` (`CategoryEncoder`)

| Tham số | Mặc định | Giải thích |
|---|---|---|
| `columns` | loại `categorical` | |
| `method` | `"onehot"` | `"onehot"`, `"ordinal"`, `"frequency"` (tỉ lệ xuất hiện trong train), `"target"` (trung bình target; cần truyền `y`, tự chia fold để tránh rò rỉ). |
| `min_frequency` | `None` | (onehot) Category hiếm hơn ngưỡng này gộp vào cột `infrequent`. |
| `max_categories` | `None` | (onehot) Số cột tối đa cho mỗi biến; phần còn lại gộp vào `infrequent`. |
| `max_unique_ratio` | `0.5` | (onehot) Cột có hơn 10 giá trị khác nhau **và** vượt tỉ lệ này × số dòng (vd 16 năm khác nhau / 20 dòng) thì dùng frequency thay vì one-hot, kèm cảnh báo, để không sinh hàng chục cột. `None` = luôn one-hot. |

### 8. `scale` (`NumericScaler`)

| Tham số | Mặc định | Giải thích |
|---|---|---|
| `columns` | loại `numeric` | Không đụng cột id, cột 0/1, cột one-hot. |
| `method` | `"standard"` | `"standard"`, `"robust"` (ít bị outlier ảnh hưởng), `"minmax"`, `"yeo-johnson"` (dữ liệu lệch, chấp nhận số âm), `"log1p"` (dữ liệu lệch không âm). |

---

## Ba lỗi khi chạy thật đã được chặn sẵn

| Tình huống | Package xử lý thế nào |
|---|---|
| **Category chưa từng thấy** (train có HN, HCM; dữ liệu mới có Đà Nẵng) | Không crash. onehot: mọi cột của biến đó = 0 (hoặc vào `infrequent`); ordinal: -1; frequency: 0; target: trung bình target. |
| **Cột không thiếu ô nào lúc train, nhưng thiếu khi chạy thật** | `MissingImputer` học giá trị điền cho **mọi** cột được chọn, không chỉ cột đang thiếu. |
| **Lệch schema** | `transform()` báo `dp.SchemaError` nếu thiếu cột hoặc sai kiểu (vd cột số giờ thành chữ). Cột thừa bị bỏ qua kèm cảnh báo `dp.SchemaWarning`; thứ tự cột luôn giống lúc fit. Cột rỗng hoàn toàn không bị coi là sai kiểu. |

Cấu trúc cột đầu ra lúc `transform` **luôn giống lúc `fit`**, kể cả cột cờ `_was_missing` và cột one-hot.

Khi chạy production, nên coi cột thừa là lỗi để phát hiện sớm việc upstream đổi tên cột:

```python
import warnings
warnings.simplefilter("error", dp.SchemaWarning)
```

**Lưu ý target encoding** (`encode: {method: target}`): package dùng `sklearn.preprocessing.TargetEncoder`, có cross-fitting chống rò rỉ target. Cross-fitting chỉ chạy khi gọi **`fit_transform(X_train, y_train)`**, hoặc khi `Preprocessor` nằm trong sklearn `Pipeline` / `cross_val_score`. Đừng gọi `fit(X_train, y_train)` rồi `transform(X_train)`, vì như vậy mỗi dòng train được mã hóa bằng chính target của nó.

---

## Dùng từng transformer, cắm vào sklearn Pipeline

Mọi transformer kế thừa `BaseEstimator` / `TransformerMixin` của sklearn và **luôn trả về DataFrame** (giữ tên cột cho Feature Engineering / Selection phía sau).

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

model = Pipeline([
    ("pre", dp.Preprocessor({"scale": True})),
    ("clf", LogisticRegression()),
])
model.fit(X_train, y_train)
model.predict(X_new)
```

```python
imputer = dp.MissingImputer(numeric="mean", add_indicator=True).fit(train)
imputer.fill_values_          # xem giá trị đã học
encoder = dp.CategoryEncoder(method="frequency").fit(train)
```

Viết bước mới cho nhóm: kế thừa `dp.BaseTransformer`, chỉ cần viết `_fit(X, y)` và `_transform(X)`. Lớp nền tự lo kiểm tra schema và trả về DataFrame.

---

## Loại cột

Khi bỏ trống `columns`, mỗi bước chọn cột theo loại do `dp.column_types(df)` phân loại:

| Loại | Nhận diện thế nào |
|---|---|
| `numeric` | Cột số |
| `categorical` | Cột chữ có giá trị lặp lại (thành phố, giới tính, …) |
| `temporal` | Cột ngày giờ |
| `boolean` | Cột đúng/sai, hoặc cột số chỉ có 0/1 |
| `id` | Mỗi dòng một giá trị (mã đơn, mã khách hàng). Với cột số, tên cột phải chứa `id` / `ma` / `code` / `key`. Bảng dưới 20 dòng không bao giờ bị coi là id. |
| `text` | Chữ dài, ít lặp lại (ghi chú, mô tả) |

Đoán sai thì: thêm cột vào `exclude`, hoặc chỉ định `columns` rõ ràng cho bước đó.

---

## Hàm tiện ích

Các hàm mà transformer dùng bên dưới; gọi riêng được khi cần.

| Hàm | Làm gì |
|---|---|
| `standardize_column_names(df)` | Đổi tên cột về `snake_case` |
| `to_numeric(df, columns, thousands_sep=",", decimal_sep=".")` | Chữ → số (`$`, `₫`, `%`, `(50)`, `1.234,5`, chú thích `[4]`) |
| `normalize_categories(df, columns, mapping)` | Gộp biến thể category |
| `column_types(df, overrides=None)` | Phân loại cột |
| `detect_numeric_columns(df)`, `detect_date_columns(df)` | Tìm cột chữ thực chất là số / ngày |

---

## Chạy test

```bash
pip install -r requirements.txt
python -m pytest -q
```
