"""
data_cleaning.py
-----------------
Cleans the raw e-commerce dataset:
  - standardizes text fields
  - handles missing values
  - removes duplicates
  - fixes invalid/negative quantities
  - caps price outliers using the IQR method
  - engineers useful derived columns (revenue, month, etc.)

Run directly:
    python src/data_cleaning.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce_sales_raw.csv"
CLEAN_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce_sales_clean.csv"


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["order_date"])
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    report = {}

    report["rows_before"] = len(df)

    # 1. Standardize text columns
    text_cols = ["category", "product_name", "sales_channel", "payment_method", "region"]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip().str.title()
        df[col] = df[col].replace("Nan", np.nan)

    # 2. Drop exact duplicate rows
    dup_count = df.duplicated(subset=["order_id"]).sum()
    df = df.drop_duplicates(subset=["order_id"], keep="first")
    report["duplicates_removed"] = int(dup_count)

    # 3. Fix negative quantities (data entry errors -> take absolute value)
    neg_qty_count = (df["quantity"] < 0).sum()
    df["quantity"] = df["quantity"].abs()
    report["negative_quantities_fixed"] = int(neg_qty_count)

    # 4. Handle missing region -> label as 'Unknown'
    missing_region = df["region"].isna().sum()
    df["region"] = df["region"].fillna("Unknown")
    report["missing_region_filled"] = int(missing_region)

    # 5. Handle missing unit_price -> impute with category median
    missing_price = df["unit_price"].isna().sum()
    df["unit_price"] = df.groupby("category")["unit_price"].transform(
        lambda s: s.fillna(s.median())
    )
    report["missing_price_imputed"] = int(missing_price)

    # 6. Cap outliers in unit_price using the IQR method
    q1, q3 = df["unit_price"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    outliers_capped = (df["unit_price"] > upper_bound).sum()
    df["unit_price"] = np.where(df["unit_price"] > upper_bound, upper_bound, df["unit_price"])
    report["price_outliers_capped"] = int(outliers_capped)

    # 7. Missing customer_rating -> impute with overall median rating
    missing_rating = df["customer_rating"].isna().sum()
    df["customer_rating"] = df["customer_rating"].fillna(df["customer_rating"].median())
    report["missing_rating_imputed"] = int(missing_rating)

    # 8. Feature engineering
    df["discount_amount"] = (df["unit_price"] * df["quantity"] * df["discount_pct"] / 100).round(2)
    df["gross_revenue"] = (df["unit_price"] * df["quantity"]).round(2)
    df["net_revenue"] = (df["gross_revenue"] - df["discount_amount"]).round(2)
    df["order_month"] = df["order_date"].dt.to_period("M").astype(str)
    df["order_weekday"] = df["order_date"].dt.day_name()
    df["age_group"] = pd.cut(
        df["customer_age"],
        bins=[17, 24, 34, 44, 54, 70],
        labels=["18-24", "25-34", "35-44", "45-54", "55-70"],
    )

    report["rows_after"] = len(df)
    df.attrs["cleaning_report"] = report
    return df


if __name__ == "__main__":
    raw_df = load_raw()
    clean_df = clean_data(raw_df)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN_PATH, index=False)

    print("=== Data Cleaning Report ===")
    for k, v in clean_df.attrs["cleaning_report"].items():
        print(f"{k}: {v}")
    print(f"\nCleaned data saved -> {CLEAN_PATH}")
