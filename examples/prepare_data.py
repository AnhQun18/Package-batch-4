"""Tạo dữ liệu gọn cho các notebook ví dụ, từ bộ dữ liệu gốc đã tải về.

Dữ liệu không đưa vào git (điều khoản của dunnhumby và MovieLens không cho phát tán lại), nên mỗi
người tự tải rồi chạy, chỉ cần truyền những bộ mình có:

    python examples/prepare_data.py --dunnhumby "<thư mục chứa transaction_data.csv>" \
                                    --ibm-bank "<thư mục chứa transactions_data.xlsx>" \
                                    --rossmann "<thư mục chứa rossmann_store_sales.parquet>" \
                                    --movielens "<thư mục chứa ml-1m.zip>" \
                                    --lending-club "<thư mục chứa LC_loans_granting_model_dataset.csv>"

Nguồn tải:
- Rossmann (bản OpenML, giấy phép Public): https://openml.org/datasets/0004/45647/dataset_45647.pq
- MovieLens 1M (chỉ dùng cho nghiên cứu): https://files.grouplens.org/datasets/movielens/ml-1m.zip
- Lending Club (Zenodo, CC BY 4.0): https://zenodo.org/records/11295916

Kết quả nằm trong examples/data/ (đã có trong .gitignore):
- dunnhumby_household_day.csv.gz: mỗi dòng là một hộ trong một ngày có mua hàng.
- ibm_bank_transactions.csv.gz: giao dịch thẻ, insufficient = 1 nếu lỗi "Insufficient Balance".
- rossmann_daily.csv.gz: doanh số theo ngày của từng cửa hàng (ngày mở cửa), kèm thông tin lịch và khuyến mãi.
- movielens_ratings.csv.gz: lượt đánh giá (user, movie, rating, ts = giây kể từ 1970).
- lending_club_loans.csv.gz: khoản vay (issued = tháng giải ngân, default = 1 nếu vỡ nợ) và thông tin lúc xin vay.
"""

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd

OUT = Path(__file__).parent / "data"
ROSSMANN_CODES = ["Store", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday", "StoreType", "Assortment",
                  "IsPromoMonth"]
ROSSMANN_NUMBERS = ["CompetitionDistance", "CompetitionOpen", "PromoOpen", "Promo2SinceWeek", "Promo2SinceYear"]


def prepare_dunnhumby(folder: Path) -> Path:
    tx = pd.read_csv(folder / "transaction_data.csv",
                     usecols=["household_key", "BASKET_ID", "DAY", "SALES_VALUE"])
    daily = (tx.groupby(["household_key", "DAY"])
               .agg(baskets=("BASKET_ID", "nunique"), sales=("SALES_VALUE", "sum"))
               .reset_index()
               .rename(columns={"DAY": "day"}))
    daily["sales"] = daily["sales"].round(2)
    path = OUT / "dunnhumby_household_day.csv.gz"
    daily.to_csv(path, index=False)
    return path


def prepare_ibm_bank(folder: Path) -> Path:
    tx = pd.read_excel(folder / "transactions_data.xlsx", usecols=["date", "client_id", "amount", "errors"])
    tx["insufficient"] = (tx["errors"] == "Insufficient Balance").astype(int)
    path = OUT / "ibm_bank_transactions.csv.gz"
    tx.drop(columns="errors").sort_values("date").to_csv(path, index=False)
    return path


def prepare_rossmann(folder: Path) -> Path:
    # Bản OpenML đã chia sẵn cột "Set" ngẫu nhiên từng dòng; gộp lại, bỏ cột đó, ghép lại ngày.
    raw = pd.read_parquet(folder / "rossmann_store_sales.parquet")
    daily = pd.DataFrame({"date": pd.to_datetime(dict(year=raw["Year"], month=raw["Month"], day=raw["Day"]))})
    for col in ROSSMANN_CODES:
        daily[col.lower()] = raw[col].astype(int)
    for col in ROSSMANN_NUMBERS:
        daily[col.lower()] = raw[col]
    daily["sales"] = raw["Sales"]
    path = OUT / "rossmann_daily.csv.gz"
    daily.sort_values(["date", "store"]).to_csv(path, index=False)
    return path


def prepare_movielens(folder: Path) -> Path:
    with zipfile.ZipFile(folder / "ml-1m.zip") as archive:
        text = archive.read("ml-1m/ratings.dat")
    ratings = pd.read_csv(io.BytesIO(text), sep="::", engine="python", names=["user", "movie", "rating", "ts"])
    path = OUT / "movielens_ratings.csv.gz"
    ratings.to_csv(path, index=False)
    return path


def prepare_lending_club(folder: Path) -> Path:
    loans = pd.read_csv(folder / "LC_loans_granting_model_dataset.csv",
                        usecols=["issue_d", "Default", "fico_n", "dti_n", "revenue", "loan_amnt", "purpose",
                                 "home_ownership_n", "emp_length"])
    loans.insert(0, "issued", pd.to_datetime(loans.pop("issue_d"), format="%b-%Y").dt.strftime("%Y-%m"))
    loans = loans.rename(columns={"Default": "default", "home_ownership_n": "home_ownership"})
    path = OUT / "lending_club_loans.csv.gz"
    loans.to_csv(path, index=False)
    return path


SOURCES = {
    "dunnhumby": (prepare_dunnhumby, "thư mục chứa transaction_data.csv"),
    "ibm_bank": (prepare_ibm_bank, "thư mục chứa transactions_data.xlsx"),
    "rossmann": (prepare_rossmann, "thư mục chứa rossmann_store_sales.parquet"),
    "movielens": (prepare_movielens, "thư mục chứa ml-1m.zip"),
    "lending_club": (prepare_lending_club, "thư mục chứa LC_loans_granting_model_dataset.csv"),
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, (_, help_text) in SOURCES.items():
        parser.add_argument("--" + name.replace("_", "-"), type=Path, help=help_text)
    args = vars(parser.parse_args())
    chosen = {name: folder for name, folder in args.items() if folder is not None}
    if not chosen:
        parser.error("cần ít nhất một bộ dữ liệu")
    OUT.mkdir(exist_ok=True)
    for name, folder in chosen.items():
        print("Đã ghi", SOURCES[name][0](folder))
