# E-Commerce Sales Data Analytics & Forecasting
### Summer Internship Capstone Project — Data Analytics with Python

The analysis covers 6,000 synthetic orders from June 2024 through May 2025. After removing 60 duplicate records and correcting data errors, net revenue totals **₹426,280.26**. Average order value is **₹71.05**.

![Monthly revenue](outputs/figures/01_monthly_revenue_trend.png)

[Project report](docs/project_report.md) · [Exploratory analysis](outputs/reports/eda_summary.txt) · [Model metrics](outputs/reports/model_performance.txt) · [All 12 figures](outputs/figures/)

The random forest achieved a test R² of 0.562 and a mean absolute error of ₹27.68 per order. The monthly trend explains only 9.2% of historical variation. Treat the three-month forecast as a baseline.

## Project overview


This project performs an end-to-end data analytics workflow on a year of
simulated e-commerce order data, covering:

1. **Data Generation** — a realistic synthetic dataset (6,000+ orders) with
   intentional real-world messiness (missing values, duplicates, outliers,
   inconsistent formatting).
2. **Data Cleaning & Preprocessing** — handling nulls, deduplication, outlier
   capping (IQR method), and feature engineering.
3. **Exploratory Data Analysis (EDA)** — revenue trends, category/region/
   channel performance, customer behavior, and correlation analysis.
4. **Data Visualization** — 10+ publication-quality charts built with
   Matplotlib and Seaborn.
5. **Predictive Analytics** — a Random Forest regression model to predict
   order revenue, plus a linear trend model to forecast future monthly sales.

This mirrors a typical real-world data analyst workflow and is designed to be
presented as a capstone project for an academic/internship review.

---

## 🗂️ Project Structure

```
capstone_project/
├── README.md                       <- This file
├── requirements.txt                <- Python dependencies
├── data/
│   ├── ecommerce_sales_raw.csv      <- Raw (messy) generated dataset
│   └── ecommerce_sales_clean.csv    <- Cleaned, analysis-ready dataset
├── src/
│   ├── generate_data.py            <- Step 1: synthetic data generator
│   ├── data_cleaning.py            <- Step 2: cleaning & feature engineering
│   ├── eda.py                      <- Step 3: exploratory data analysis
│   ├── visualization.py            <- Step 4: chart generation
│   ├── forecasting.py              <- Step 5: ML model + revenue forecast
│   └── main.py                     <- Runs the entire pipeline end-to-end
├── outputs/
│   ├── figures/                    <- All generated PNG charts (12 total)
│   └── reports/                    <- Text reports (EDA summary, model metrics)
└── docs/
    └── project_report.md           <- Full written capstone report
```

---

## ⚙️ Setup Instructions

1. Clone the repository with Python 3.12 installed:
   ```bash
   git clone https://github.com/manikanta-29/capstone_project.git
   cd capstone_project
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the full pipeline** (reuses the raw CSV if present):
   ```bash
   cd src
   python -X utf8 main.py
   ```

   This will:
   - Generate the raw dataset (`data/ecommerce_sales_raw.csv`)
   - Produce the cleaned dataset (`data/ecommerce_sales_clean.csv`)
   - Print and save an EDA summary (`outputs/reports/eda_summary.txt`)
   - Save 12 charts to `outputs/figures/`
   - Train the ML model and save a forecast + performance report
     (`outputs/reports/model_performance.txt`)

   You can also run any stage individually, e.g. `python eda.py` or
   `python visualization.py`, since the cleaned CSV is cached in `data/`.

---

## 📊 Key Deliverables

| File | Description |
|---|---|
| `outputs/figures/01_monthly_revenue_trend.png` | Revenue trend across 12 months, showing festive-season seasonality |
| `outputs/figures/02_revenue_by_category.png` | Revenue breakdown by product category |
| `outputs/figures/09_weekday_category_heatmap.png` | Cross-tab of weekday vs category revenue |
| `outputs/figures/10_correlation_matrix.png` | Correlation heatmap of numeric features |
| `outputs/figures/11_revenue_forecast.png` | 3-month ahead revenue forecast |
| `outputs/figures/12_feature_importance.png` | Feature importance from the Random Forest model |
| `outputs/reports/eda_summary.txt` | Full text summary of exploratory analysis |
| `outputs/reports/model_performance.txt` | Model accuracy metrics (MAE, R²) and forecast values |
| `docs/project_report.md` | Complete written report suitable for submission |

---

## 🧠 Tech Stack

- **Python 3.10+**
- **pandas / numpy** — data manipulation
- **matplotlib / seaborn** — visualization
- **scikit-learn** — machine learning (Random Forest, Linear Regression)

---

## 🎓 How to Present This for Your Review

- Walk through the pipeline stages in order (generation → cleaning → EDA →
  visualization → modeling) — this maps naturally to a presentation flow.
- Use `docs/project_report.md` as your written report / abstract.
- Use the charts in `outputs/figures/` directly in your slides.
- Be ready to explain: why IQR was used for outlier capping, why Random
  Forest was chosen for revenue prediction, and what the seasonality in the
  monthly trend implies for business strategy (see report for talking points).

---

## 🔄 Customizing with Your Own Data

To adapt this project to a real dataset instead of synthetic data:
1. Replace `data/ecommerce_sales_raw.csv` with your own CSV (matching or
   adapting the column schema in `generate_data.py`).
2. Adjust column names/logic in `data_cleaning.py` as needed.
3. Re-run `python -X utf8 main.py` from the `src/` folder.
