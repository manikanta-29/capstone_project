"""
main.py
-------
Runs the entire capstone project pipeline end-to-end:
  1. Generate raw synthetic data (skipped if data already exists)
  2. Clean the data
  3. Run EDA
  4. Generate visualizations
  5. Train forecasting / prediction models

Run this single file to reproduce the whole project:
    python src/main.py
"""

from pathlib import Path

import generate_data
import data_cleaning
import eda
import visualization
import forecasting

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce_sales_raw.csv"


def main():
    print("STEP 1: Generating raw dataset...")
    if not RAW_PATH.exists():
        df_raw = generate_data.generate_dataset()
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_raw.to_csv(RAW_PATH, index=False)
        print(f"  -> {len(df_raw)} rows saved to {RAW_PATH}")
    else:
        print(f"  -> Raw data already exists at {RAW_PATH}, skipping generation.")

    print("\nSTEP 2: Cleaning data...")
    raw_df = data_cleaning.load_raw()
    clean_df = data_cleaning.clean_data(raw_df)
    data_cleaning.CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(data_cleaning.CLEAN_PATH, index=False)
    for k, v in clean_df.attrs["cleaning_report"].items():
        print(f"  {k}: {v}")

    print("\nSTEP 3: Running exploratory data analysis...")
    summary = eda.run_eda(clean_df)
    eda.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    eda.REPORT_PATH.write_text(summary, encoding="utf-8")
    print(f"  -> EDA summary saved to {eda.REPORT_PATH}")

    print("\nSTEP 4: Generating visualizations...")
    visualization.generate_all_charts(clean_df)

    print("\nSTEP 5: Training forecasting & prediction models...")
    results = forecasting.train_revenue_model(clean_df)
    print(f"  Revenue prediction model -> MAE: ₹{results['mae']:.2f}, R²: {results['r2']:.3f}")
    forecasting.plot_feature_importance(
        results["model"],
        cat_features=["category", "region", "sales_channel", "payment_method"],
        num_features=["quantity", "discount_pct", "customer_age"],
    )
    monthly, forecast_df, r2_trend = forecasting.forecast_monthly_revenue(clean_df)
    forecasting.plot_forecast(monthly, forecast_df)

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
    forecasting.REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    forecasting.REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"  -> Model performance report saved to {forecasting.REPORT_PATH}")

    print("\n✅ Pipeline complete! Check the 'outputs/' folder for charts and reports.")


if __name__ == "__main__":
    main()
