# data_processing: chia train / val / test đúng cách cho từng bài toán

Mỗi bài toán có dữ liệu phụ thuộc theo thời gian theo một kiểu riêng, nên cần một cách chia riêng để không rò rỉ thông tin từ tương lai:

| Bài toán | Hàm | Chia theo |
|---|---|---|
| Propensity, churn (mua / rời bỏ trong H ngày tới) | [`temporal_split`](#temporal_split), `split_of`, `to_day_index` | Lưới cutoff chung; bỏ cutoff có nhãn chồng sang tập sau |
| Dự báo chuỗi thời gian (doanh số, nhu cầu) | [`backtest_split`](#backtest_split-dự-báo-chuỗi-thời-gian), `backtest_indices` | Nhiều mốc dự báo (rolling-origin backtest) |
| Hệ gợi ý | [`leave_last_out`](#leave_last_out-hệ-gợi-ý) | Tương tác cuối của từng người, hoặc mốc thời gian chung |
| Chấm điểm tín dụng (vỡ nợ) | [`vintage_split`](#vintage_split-chấm-điểm-tín-dụng) | Vintage giải ngân; loại vintage chưa đủ thời gian quan sát nhãn |

Mọi hàm nhận thời gian bằng **số kỳ** (ngày / tuần / tháng thứ mấy) hoặc **ngày tháng**. Độ dài ghi bằng số kỳ, hoặc với ngày tháng: `7` (ngày), `"7D"`, `"4W"`, `"3M"` (tháng theo lịch), `"1Q"`, `"1Y"`. Cách chia hợp lệ nhưng dễ hiểu nhầm thì có cảnh báo `dp.SplitWarning`; sai thì báo `ValueError` bằng tiếng Việt.

**Propensity.** Tại mỗi mốc thời gian (cutoff) t, đặc trưng chỉ dùng dữ liệu **đến hết ngày t**, nhãn là có sự kiện trong **(t, t + H]**. Không chia ngẫu nhiên từng dòng, mà chia **các cutoff** theo thời gian: cũ để học, giữa để chọn mô hình, mới nhất để đánh giá.

## Cài đặt

```bash
pip install "git+https://github.com/AnhQun18/Package-batch-4.git@kien"   # cài thẳng từ Git
pip install -e ".[dev]"                                                   # hoặc trong thư mục repo, kèm pytest
```

## Dùng

```python
import data_processing as dp

# Dữ liệu chỉ có số ngày (vd Dunnhumby, ngày 1..711)
split = dp.temporal_split(start=200, end=711, horizon=7, val="14W", test="16W")
# -> train 200..494 (43 cutoff), val 501..592 (14), test 599..704 (16)

# Dữ liệu có cột ngày tháng: cấu hình bằng ngày và thời lượng
split = dp.temporal_split(start="2024-07-01", end="2025-06-30", horizon="7D", val="8W", test="8W")

features["split"] = dp.split_of(features["cutoff"], split)              # gắn train / val / test cho bảng đặc trưng
df["day"] = dp.to_day_index(df["order_time"], origin="2024-01-01")      # ngày giờ -> số ngày; origin cố định cho cả dự án
```

## Ví dụ

| Notebook | Nội dung |
|---|---|
| [examples/dunnhumby_split.ipynb](../examples/dunnhumby_split.ipynb) | dunnhumby *The Complete Journey*, thời gian bằng **số ngày**: dự đoán hộ mua hàng trong 7 ngày tới; chọn `start`, biểu đồ lưới cutoff, bảng đặc trưng theo cutoff, AUC trên val / test; cutoff mỗi ngày (`spacing=1`) |
| [examples/ibm_bank_split.ipynb](../examples/ibm_bank_split.ipynb) | Bộ giao dịch thẻ của IBM, thời gian bằng **ngày tháng**: dự đoán khách gặp lỗi không đủ số dư trong 4 tuần tới; nhãn 4 tuần với cutoff hằng tuần (hàm tự bỏ cutoff ở ranh giới), các cảnh báo, lỗi của `split_of`, đối chiếu với `to_day_index` |
| [examples/rossmann_backtest.ipynb](../examples/rossmann_backtest.ipynb) | `backtest_split` trên Rossmann (1.115 cửa hàng, theo ngày): 4 fold 6 tuần + holdout; từng fold phát hiện một dòng dữ liệu lỗi; chia ngẫu nhiên lạc quan hơn backtest khoảng 20%; cửa sổ mở rộng và trượt; `gap` |
| [examples/movielens_leave_last_out.ipynb](../examples/movielens_leave_last_out.ipynb) | `leave_last_out` trên MovieLens 1M: đánh giá theo lô cùng giây (`group_ties`), mốc thời gian chung; cùng một mô hình mà Hit@10 thay đổi hơn gấp đôi theo cách chia |
| [examples/lending_club_vintage.ipynb](../examples/lending_club_vintage.ipynb) | `vintage_split` trên Lending Club 2007–2018: vintage chưa đủ nhãn làm lệch tỉ lệ vỡ nợ; cửa sổ 60 so với 36 tháng; AUC out-of-time thấp hơn val cùng thời kỳ; `val`, `gap`, `train_from` |

Dữ liệu không có trong git (điều khoản của dunnhumby và MovieLens không cho phát tán lại). Tải bộ gốc rồi tạo bản gọn, chỉ cần truyền những bộ mình có:

```bash
python examples/prepare_data.py --dunnhumby "<thư mục chứa transaction_data.csv>" \
                                --ibm-bank "<thư mục chứa transactions_data.xlsx>" \
                                --rossmann "<thư mục chứa rossmann_store_sales.parquet>" \
                                --movielens "<thư mục chứa ml-1m.zip>" \
                                --lending-club "<thư mục chứa LC_loans_granting_model_dataset.csv>"
```

Nguồn: Rossmann bản OpenML (`https://openml.org/datasets/0004/45647/dataset_45647.pq`, giấy phép Public); MovieLens 1M (`https://files.grouplens.org/datasets/movielens/ml-1m.zip`, chỉ dùng cho nghiên cứu); Lending Club (`https://zenodo.org/records/11295916`, CC BY 4.0).

Notebook cần thêm `scikit-learn` và `matplotlib` (không phải phụ thuộc của package).

## `temporal_split`

| Tham số | Ý nghĩa |
|---|---|
| `start` | Cutoff đầu tiên. Nên để sau giai đoạn khách mới gia nhập, khi mọi khách đã có đủ lịch sử. Số ngày dạng `200` hay `200.0` đều được |
| `end` | Ngày cuối cùng có dữ liệu; cutoff cuối là ngày còn đủ H ngày nhãn |
| `horizon` | Độ dài cửa sổ nhãn H (`7`, `"7D"`) |
| `val`, `test` | Độ dài thời gian của tập validation / test (`"14W"`, `98`) |
| `spacing` | Khoảng cách giữa hai cutoff, mặc định bằng `horizon` để mỗi ngày làm nhãn đúng một lần. Nhỏ hơn `horizon` để có nhiều mẫu hơn |

`start` và `end` cùng là số ngày, hoặc cùng là ngày tháng; kết quả trả về cùng kiểu với `start`. Độ dài ghi bằng số ngày (`7`) hoặc chuỗi thời lượng (`"7D"`, `"16W"`), phải là số ngày nguyên.

**Cutoff dày hơn cửa sổ nhãn** (`spacing` < `horizon`, vd cutoff mỗi ngày, nhãn 7 ngày): hàm tự bỏ các cutoff cuối của train và của val có nhãn chồng sang tập sau, để không rò rỉ.

**Báo lỗi** (`ValueError`) khi: một tập bị rỗng; `start` và `end` khác kiểu; độ dài không phải số ngày nguyên (vd `"36h"`, `7.5`).

**Cảnh báo** (`dp.SplitWarning`) khi cách chia hợp lệ nhưng dễ hiểu nhầm:
- `spacing` > `horizon`: có ngày không bao giờ làm nhãn;
- `val` / `test` không chia hết cho `spacing` (vd `val="10D"` với cutoff cách 7 ngày thực tế chỉ được 7 ngày);
- có cutoff bị bỏ vì nhãn chồng sang tập sau;
- vài ngày cuối trước `end` không được dùng làm nhãn (kèm cách chỉnh `start` / `end`).

Muốn coi cảnh báo là lỗi: `warnings.simplefilter("error", dp.SplitWarning)`.

## `split_of`

Gắn `"train"` / `"val"` / `"test"` cho cột cutoff của bảng đặc trưng. Cutoff không thuộc lưới nhận NaN, để dễ phát hiện dòng lệch. Nếu **không cutoff nào** khớp lưới thì báo lỗi, vì gần như chắc chắn hai bên khác kiểu (số ngày với ngày tháng) hoặc cột ngày còn phần giờ (dùng `.dt.normalize()`).

## `to_day_index`

Đổi cột ngày giờ thành số ngày nguyên, bỏ phần giờ trong ngày. **Bắt buộc có `origin`** (ngày được đánh số 1), cố định cho cả dự án: nếu lấy theo ngày sớm nhất của dữ liệu, lô dữ liệu mới sẽ được đánh số khác và lệch với cutoff. Dữ liệu có múi giờ: đổi về giờ địa phương trước khi gọi.

## `backtest_split`: dự báo chuỗi thời gian

Dự báo h kỳ tới không đánh giá bằng một lần chia, mà dời **mốc dự báo** nhiều lần: mỗi fold train trên dữ liệu đến hết mốc, dự báo h kỳ sau đó. Fold mới nhất kết thúc đúng ở `end`.

```python
folds = dp.backtest_split(start="2023-01-01", end="2024-12-31", horizon="4W", n_folds=6,
                          gap=2, val="4W", holdout="8W")
for f in dp.backtest_indices(df["date"], folds):          # nhiều chuỗi (cửa hàng × ngày) cũng được
    if f["role"] == "backtest":
        model.fit(X.iloc[f["train"]], y.iloc[f["train"]])  # f["val"] cho early stopping
        evaluate(model, X.iloc[f["test"]], y.iloc[f["test"]])

cv = [(f["train"], f["test"]) for f in dp.backtest_indices(df["date"], folds) if f["role"] == "backtest"]
cross_val_score(model, X, y, cv=cv)                        # dùng thẳng với sklearn
```

| Tham số | Ý nghĩa |
|---|---|
| `horizon` | Số kỳ dự báo h |
| `step` | Khoảng cách giữa hai mốc; mặc định = `horizon` (các đoạn test nối liền). Nhỏ hơn: các đoạn test chồng nhau (hợp lệ) |
| `n_folds` | Số fold gần nhất; bỏ trống = mọi fold tạo được |
| `window` | Bỏ trống = cửa sổ mở rộng (train từ `start`). Có giá trị = cửa sổ trượt dài cố định; fold không đủ dài bị bỏ |
| `gap` | Khoảng giữa dữ liệu cuối cùng biết được và kỳ dự báo đầu tiên (dữ liệu về trễ); không thuộc train lẫn test |
| `val` | Đoạn cuối của train mỗi fold làm validation |
| `holdout` | Đoạn cuối cùng giữ làm test chung, không fold nào chạm vào (kể cả khoảng `gap` của nó) |
| `min_train` | Độ dài train tối thiểu; mặc định = `horizon` |

Kết quả là bảng các fold (`train_start`, `train_end`, `val_start`, `val_end`, `test_start`, `test_end`, tính cả hai đầu). Cảnh báo khi `step` > `horizon` (có kỳ không được đánh giá). Độ dài theo tháng khớp đúng đầu và cuối tháng.

## `leave_last_out`: hệ gợi ý

```python
df["split"] = dp.leave_last_out(df, user="user_id", time="ts", n_test=1, n_val=1)          # theo từng người
df["split"] = dp.leave_last_out(df, user="user_id", time="ts", test_from="2024-06-01")     # mốc thời gian chung
```

| Tình huống | Tham số |
|---|---|
| Giữ N lần cuối làm test, N lần trước làm val | `n_test`, `n_val` |
| Một giỏ hàng / phiên (nhiều dòng cùng thời điểm) luôn nằm cùng một tập | `group_ties=True` (mặc định) |
| Người dùng quá ít tương tác: chỉ để train hoặc loại hẳn | `min_train`, `short_users="train"` / `"drop"` (có cảnh báo) |
| Chỉ đánh giá món mới với người đó (bỏ mua lại); tương tác sau đó bị loại | `item=`, `new_items_only=True` |
| Không ai có dữ liệu train nằm sau thời điểm test của người khác | `test_from`, `val_from` (giữ `n_test` lần đầu sau mốc; `None` = giữ hết) |
| Đánh giá cả người chưa có lịch sử (cold-start) | `min_train=0` |
| Món trong test chưa từng có trong train | Cảnh báo khi truyền `item=` |

Kết quả là `"train"` / `"val"` / `"test"` cho từng dòng, NaN cho dòng bị loại. Theo mốc thời gian chung, dữ liệu sau mốc **không bao giờ** được đưa vào train, kể cả của người dùng ít tương tác.

## `vintage_split`: chấm điểm tín dụng

Mỗi khoản vay có mốc riêng là ngày giải ngân; nhãn vỡ nợ chỉ biết chắc sau khi qua hết cửa sổ quan sát.

```python
df["split"] = dp.vintage_split(df["disbursed_at"], performance="12M", observed_until="2024-12-31",
                               test="6M", val="6M")
```

| Tình huống | Tham số |
|---|---|
| Cửa sổ quan sát nhãn; vintage chưa qua hết thì là `"immature"` (không học, không đánh giá) | `performance`, `observed_until` |
| Gom theo tháng / quý / tuần / năm, hoặc xét từng khoản vay | `vintage="M"` (mặc định), `"Q"`, `"W"`, `"Y"`, `"D"` |
| Test out-of-time: các vintage đủ nhãn gần nhất | `test` |
| Val out-of-time ngay trước test, **hoặc** val ngẫu nhiên cùng thời kỳ train (phân tầng theo nhãn) | `val`, hoặc `val_fraction` + `labels` |
| Khoảng trống giữa các tập (vd đổi chính sách cho vay) | `gap` |
| Bỏ vintage quá cũ | `train_from` |
| Dữ liệu ghi bằng số kỳ (tháng thứ mấy) | `origination`, `performance`... đều là số |

Một vintage không bao giờ bị tách ra hai tập. Độ dài không khớp ranh giới vintage (vd `test="10W"` với vintage tháng) thì vintage bị cắt đôi không được lấy, kèm cảnh báo.

## Chạy test

```bash
pip install -e ".[dev]"
python -m pytest -q
```
