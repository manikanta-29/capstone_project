"""
forecasting.py
---------------
Builds a simple, explainable machine learning model to predict order-level
net revenue from order attributes, and a monthly sales forecast using linear
trend + seasonality. This gives the capstone project a predictive-analytics
component in addition to descriptive EDA.

Run directly:
    python src/forecasting.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

CLEAN_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce_sales_clean.csv"
FIG_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"
REPORT_PATH = Path(__file__).resolve().parent.parent / "outputs" / "reports" / "model_performance.txt"


def load_clean(path: Path = CLEAN_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["order_date"])


def train_revenue_model(df: pd.DataFrame):
    """Predicts order-level net_revenue from order attributes using Random Forest."""
    features = ["category", "region", "sales_channel", "payment_method",
                "quantity", "discount_pct", "customer_age"]
    target = "net_revenue"

    X = df[features]
    y = df[target]

    cat_features = ["category", "region", "sales_channel", "payment_method"]
    num_features = ["quantity", "discount_pct", "customer_age"]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ], remainder="passthrough")

    model = Pipeline([
        ("preprocess", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    results = {"mae": mae, "r2": r2, "model": model, "X_test": X_test, "y_test": y_test, "preds": preds}
    return results


def forecast_monthly_revenue(df: pd.DataFrame, months_ahead=3):
    """Simple linear trend forecast on monthly aggregated net revenue."""
    monthly = df.groupby("order_month")["net_revenue"].sum().sort_index().reset_index()
    monthly["t"] = np.arange(len(monthly))

    lr = LinearRegression()
    lr.fit(monthly[["t"]], monthly["net_revenue"])

    future_t = pd.DataFrame({"t": np.arange(len(monthly), len(monthly) + months_ahead)})
    future_preds = lr.predict(future_t)

    last_period = pd.Period(monthly["order_month"].iloc[-1])
    future_months = [str(last_period + i) for i in range(1, months_ahead + 1)]

    forecast_df = pd.DataFrame({"order_month": future_months, "forecast_revenue": future_preds})
    return monthly, forecast_df, lr.score(monthly[["t"]], monthly["net_revenue"])


def plot_forecast(monthly, forecast_df):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly["order_month"], monthly["net_revenue"], marker="o", label="Actual", color="#2E86AB")
    ax.plot(forecast_df["order_month"], forecast_df["forecast_revenue"], marker="o",
            linestyle="--", label="Forecast", color="#E63946")
    ax.set_title("Monthly Revenue: Actual vs Forecast (Linear Trend)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Net Revenue (₹)")
    ax.legend()
    plt.xticks(rotation=45, ha="right")
    fig.savefig(FIG_DIR / "11_revenue_forecast.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {FIG_DIR / '11_revenue_forecast.png'}")


def plot_feature_importance(model, cat_features, num_features):
    encoder = model.named_steps["preprocess"].named_transformers_["cat"]
    encoded_names = list(encoder.get_feature_names_out(cat_features))
    all_names = encoded_names + num_features

    importances = model.named_steps["regressor"].feature_importances_
    fi = pd.Series(importances, index=all_names).sort_values(ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(9, 6))
    fi.sort_values().plot(kind="barh", ax=ax, color="#457B9D")
    ax.set_title("Top Feature Importances - Revenue Prediction Model")
    ax.set_xlabel("Importance")
    fig.savefig(FIG_DIR / "12_feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {FIG_DIR / '12_feature_importance.png'}")


if __name__ == "__main__":
    df = load_clean()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Training revenue prediction model...")
    results = train_revenue_model(df)
    print(f"MAE: ₹{results['mae']:.2f}")
    print(f"R² Score: {results['r2']:.3f}")

    plot_feature_importance(
        results["model"],
        cat_features=["category", "region", "sales_channel", "payment_method"],
        num_features=["quantity", "discount_pct", "customer_age"],
    )

    print("\nForecasting next 3 months of revenue...")
    monthly, forecast_df, r2_trend = forecast_monthly_revenue(df)
    print(forecast_df.round(2).to_string(index=False))
    plot_forecast(monthly, forecast_df)

    report_lines = [
        "=== Model Performance Report ===",
        "",
        "1. Order-Level Revenue Prediction (Random Forest Regressor)",
        f"   Mean Absolute Error: ₹{results['mae']:.2f}",
        f"   R² Score: {results['r2']:.3f}",
        "",
        "2. Monthly Revenue Forecast (Linear Trend Model)",
        f"   Trend R² Score: {r2_trend:.3f}",
        forecast_df.round(2).to_string(index=False),
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nModel performance report saved -> {REPORT_PATH}")
