"""
eda.py
------
Performs exploratory data analysis on the cleaned dataset and prints/saves
key summary statistics and business insights used in the final report.

Run directly:
    python src/eda.py
"""

import pandas as pd
from pathlib import Path

CLEAN_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce_sales_clean.csv"
REPORT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "reports" / "eda_summary.txt"


def load_clean(path: Path = CLEAN_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["order_date"])


def run_eda(df: pd.DataFrame) -> str:
    lines = []

    def add(title):
        lines.append("\n" + "=" * 70)
        lines.append(title)
        lines.append("=" * 70)

    add("DATASET OVERVIEW")
    lines.append(f"Total orders: {len(df):,}")
    lines.append(f"Date range: {df['order_date'].min().date()} to {df['order_date'].max().date()}")
    lines.append(f"Total net revenue: ₹{df['net_revenue'].sum():,.2f}")
    lines.append(f"Average order value: ₹{df['net_revenue'].mean():,.2f}")

    add("REVENUE BY CATEGORY")
    cat_rev = df.groupby("category")["net_revenue"].agg(["sum", "mean", "count"]).sort_values("sum", ascending=False)
    cat_rev.columns = ["total_revenue", "avg_order_value", "num_orders"]
    lines.append(cat_rev.round(2).to_string())

    add("REVENUE BY REGION")
    region_rev = df.groupby("region")["net_revenue"].sum().sort_values(ascending=False)
    lines.append(region_rev.round(2).to_string())

    add("REVENUE BY SALES CHANNEL")
    channel_rev = df.groupby("sales_channel")["net_revenue"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    lines.append(channel_rev.round(2).to_string())

    add("MONTHLY REVENUE TREND")
    monthly = df.groupby("order_month")["net_revenue"].sum().sort_index()
    lines.append(monthly.round(2).to_string())

    add("TOP 5 BEST-SELLING PRODUCTS (by quantity sold)")
    top_products = df.groupby("product_name")["quantity"].sum().sort_values(ascending=False).head(5)
    lines.append(top_products.to_string())

    add("CUSTOMER RATING SUMMARY")
    lines.append(df["customer_rating"].describe().round(2).to_string())

    add("REVENUE BY AGE GROUP")
    age_rev = df.groupby("age_group", observed=True)["net_revenue"].sum().sort_values(ascending=False)
    lines.append(age_rev.round(2).to_string())

    add("DISCOUNT IMPACT")
    discount_corr = df["discount_pct"].corr(df["quantity"])
    lines.append(f"Correlation between discount % and quantity purchased: {discount_corr:.3f}")

    add("BUSY WEEKDAYS")
    weekday_rev = df.groupby("order_weekday")["net_revenue"].sum().sort_values(ascending=False)
    lines.append(weekday_rev.round(2).to_string())

    return "\n".join(lines)


if __name__ == "__main__":
    df = load_clean()
    summary = run_eda(df)
    print(summary)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(summary, encoding="utf-8")
    print(f"\n\nEDA summary saved -> {REPORT_PATH}")
