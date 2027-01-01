"""
visualization.py
-----------------
Generates all charts for the capstone project and saves them as PNG files
in outputs/figures/. Uses matplotlib + seaborn.

Run directly:
    python src/visualization.py
"""

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for headless environments

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

CLEAN_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce_sales_clean.csv"
FIG_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"

sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"


def load_clean(path: Path = CLEAN_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["order_date"])


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {path}")


def plot_monthly_revenue(df):
    monthly = df.groupby("order_month")["net_revenue"].sum().sort_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly.index, monthly.values, marker="o", linewidth=2, color="#2E86AB")
    ax.fill_between(range(len(monthly)), monthly.values, alpha=0.15, color="#2E86AB")
    ax.set_title("Monthly Net Revenue Trend (Jun 2024 - May 2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Net Revenue (₹)")
    plt.xticks(rotation=45, ha="right")
    save(fig, "01_monthly_revenue_trend.png")


def plot_category_revenue(df):
    cat_rev = df.groupby("category")["net_revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=cat_rev.values, y=cat_rev.index, hue=cat_rev.index, ax=ax, palette="crest", legend=False)
    ax.set_title("Total Revenue by Product Category")
    ax.set_xlabel("Net Revenue (₹)")
    ax.set_ylabel("")
    save(fig, "02_revenue_by_category.png")


def plot_region_share(df):
    region_rev = df.groupby("region")["net_revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 7))
    colors = sns.color_palette("Set2", len(region_rev))
    ax.pie(
        region_rev.values, labels=region_rev.index, autopct="%1.1f%%",
        startangle=90, colors=colors, wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    ax.set_title("Revenue Share by Region")
    save(fig, "03_revenue_share_by_region.png")


def plot_channel_comparison(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    channel_stats = df.groupby("sales_channel").agg(
        total_revenue=("net_revenue", "sum"), orders=("order_id", "count")
    ).sort_values("total_revenue", ascending=False)
    sns.barplot(x=channel_stats.index, y=channel_stats["total_revenue"], hue=channel_stats.index, ax=ax, palette="mako", legend=False)
    ax.set_title("Revenue by Sales Channel")
    ax.set_xlabel("Sales Channel")
    ax.set_ylabel("Net Revenue (₹)")
    save(fig, "04_revenue_by_channel.png")


def plot_price_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["unit_price"], bins=40, kde=True, ax=ax, color="#6A4C93")
    ax.set_title("Distribution of Unit Prices (After Outlier Capping)")
    ax.set_xlabel("Unit Price (₹)")
    save(fig, "05_price_distribution.png")


def plot_rating_by_category(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="category", y="customer_rating", hue="category", ax=ax, palette="Set3", legend=False)
    ax.set_title("Customer Rating Distribution by Category")
    ax.set_xlabel("")
    ax.set_ylabel("Customer Rating (1-5)")
    plt.xticks(rotation=20, ha="right")
    save(fig, "06_rating_by_category.png")


def plot_age_group_revenue(df):
    age_rev = df.groupby("age_group", observed=True)["net_revenue"].sum().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=age_rev.index.astype(str), y=age_rev.values, hue=age_rev.index.astype(str), ax=ax, palette="flare", legend=False)
    ax.set_title("Revenue by Customer Age Group")
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Net Revenue (₹)")
    save(fig, "07_revenue_by_age_group.png")


def plot_discount_vs_quantity(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.regplot(
        data=df, x="discount_pct", y="quantity", ax=ax,
        scatter_kws={"alpha": 0.2, "s": 15, "color": "#F4A261"},
        line_kws={"color": "#E63946"},
    )
    ax.set_title("Discount % vs Quantity Purchased")
    ax.set_xlabel("Discount (%)")
    ax.set_ylabel("Quantity")
    save(fig, "08_discount_vs_quantity.png")


def plot_weekday_heatmap(df):
    pivot = df.pivot_table(
        index="order_weekday", columns="category", values="net_revenue", aggfunc="sum"
    )
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = pivot.reindex(weekday_order)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt=".0f", ax=ax, cbar_kws={"label": "Net Revenue (₹)"})
    ax.set_title("Revenue Heatmap: Weekday vs Category")
    ax.set_xlabel("")
    ax.set_ylabel("")
    save(fig, "09_weekday_category_heatmap.png")


def plot_correlation_matrix(df):
    numeric_cols = ["unit_price", "quantity", "discount_pct", "customer_rating", "customer_age", "net_revenue"]
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("Correlation Matrix of Numeric Features")
    save(fig, "10_correlation_matrix.png")


def generate_all_charts(df):
    plot_monthly_revenue(df)
    plot_category_revenue(df)
    plot_region_share(df)
    plot_channel_comparison(df)
    plot_price_distribution(df)
    plot_rating_by_category(df)
    plot_age_group_revenue(df)
    plot_discount_vs_quantity(df)
    plot_weekday_heatmap(df)
    plot_correlation_matrix(df)


if __name__ == "__main__":
    df = load_clean()
    generate_all_charts(df)
    print("\nAll charts generated successfully.")
