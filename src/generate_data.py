"""
generate_data.py
-----------------
Generates a realistic synthetic e-commerce sales dataset for the capstone
project. The dataset intentionally includes some messiness (missing values,
duplicates, inconsistent text casing, outliers) so the cleaning stage has
real work to do — this mirrors what raw business data usually looks like.

Run directly:
    python src/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce_sales_raw.csv"

CATEGORIES = {
    "Electronics": ["Wireless Earbuds", "Smartphone Case", "Bluetooth Speaker", "Laptop Stand", "USB-C Cable"],
    "Home & Kitchen": ["Air Fryer", "Coffee Maker", "Non-stick Pan Set", "Vacuum Cleaner", "Blender"],
    "Fashion": ["Running Shoes", "Denim Jacket", "Cotton T-Shirt", "Leather Wallet", "Sunglasses"],
    "Beauty": ["Face Serum", "Shampoo", "Lipstick", "Sunscreen", "Perfume"],
    "Sports": ["Yoga Mat", "Dumbbell Set", "Cycling Helmet", "Water Bottle", "Resistance Bands"],
}

REGIONS = ["North", "South", "East", "West", "Central"]
CHANNELS = ["Website", "Mobile App", "Marketplace"]
PAYMENT_METHODS = ["Credit Card", "Debit Card", "UPI", "Net Banking", "Cash on Delivery"]

N_RECORDS = 6000


def generate_dataset(n=N_RECORDS) -> pd.DataFrame:
    dates = pd.date_range("2024-06-01", "2025-05-31", freq="D")
    # Weight sales toward Oct-Jan (festive/holiday season) for a realistic seasonal pattern
    date_weights = np.array([
        1.6 if d.month in (10, 11, 12) else
        1.3 if d.month == 1 else
        0.8 if d.month in (4, 5) else
        1.0
        for d in dates
    ])
    date_weights = date_weights / date_weights.sum()
    order_dates = np.random.choice(dates, size=n, p=date_weights)

    rows = []
    for i in range(n):
        category = np.random.choice(list(CATEGORIES.keys()), p=[0.28, 0.22, 0.22, 0.14, 0.14])
        product = np.random.choice(CATEGORIES[category])

        base_price = {
            "Electronics": 45, "Home & Kitchen": 60, "Fashion": 30, "Beauty": 20, "Sports": 35,
        }[category]
        unit_price = round(np.random.gamma(4, base_price / 4), 2)

        quantity = np.random.choice([1, 2, 3, 4, 5], p=[0.5, 0.25, 0.13, 0.07, 0.05])
        discount_pct = np.random.choice([0, 5, 10, 15, 20, 30], p=[0.35, 0.2, 0.2, 0.15, 0.07, 0.03])

        region = np.random.choice(REGIONS)
        channel = np.random.choice(CHANNELS, p=[0.45, 0.4, 0.15])
        payment = np.random.choice(PAYMENT_METHODS)

        rating = np.clip(np.random.normal(4.1, 0.9), 1, 5)
        rating = round(rating) if np.random.rand() > 0.08 else np.nan  # some missing ratings

        customer_age = int(np.clip(np.random.normal(33, 10), 18, 70))

        row = {
            "order_id": f"ORD{100000 + i}",
            "order_date": pd.Timestamp(order_dates[i]),
            "category": category,
            "product_name": product,
            "unit_price": unit_price,
            "quantity": quantity,
            "discount_pct": discount_pct,
            "region": region,
            "sales_channel": channel,
            "payment_method": payment,
            "customer_rating": rating,
            "customer_age": customer_age,
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # --- Inject realistic messiness for the cleaning stage ---
    # 1. Inconsistent text casing / whitespace
    df.loc[df.sample(frac=0.05, random_state=1).index, "category"] = df["category"].str.upper()
    df.loc[df.sample(frac=0.03, random_state=2).index, "sales_channel"] = " " + df["sales_channel"] + " "

    # 2. Missing values in a few columns
    missing_idx = df.sample(frac=0.02, random_state=3).index
    df.loc[missing_idx, "unit_price"] = np.nan
    df.loc[df.sample(frac=0.015, random_state=4).index, "region"] = np.nan

    # 3. Duplicate rows
    dupes = df.sample(frac=0.01, random_state=5)
    df = pd.concat([df, dupes], ignore_index=True)

    # 4. A few extreme outliers in unit_price (data entry errors)
    outlier_idx = df.sample(n=8, random_state=6).index
    df.loc[outlier_idx, "unit_price"] = df.loc[outlier_idx, "unit_price"] * 50

    # 5. Negative quantity typos (returns entered incorrectly)
    neg_idx = df.sample(n=5, random_state=7).index
    df.loc[neg_idx, "quantity"] = -df.loc[neg_idx, "quantity"]

    df = df.sample(frac=1, random_state=8).reset_index(drop=True)  # shuffle
    return df


if __name__ == "__main__":
    df = generate_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} rows -> {OUTPUT_PATH}")
