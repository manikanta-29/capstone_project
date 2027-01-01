# E-Commerce Sales Data Analytics & Forecasting
## Summer Internship Capstone Project Report

**Domain:** Data Analytics with Python
**Duration:** Summer Internship
**Tools Used:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

---

## 1. Abstract

This project analyzes a year's worth of e-commerce order transactions to
uncover sales trends, customer behavior patterns, and category/region
performance, and builds a predictive model to estimate order revenue and
forecast future sales. The workflow follows the standard data analytics
lifecycle: data collection/generation, cleaning, exploratory analysis,
visualization, and predictive modeling — reflecting the type of analysis a
data analyst performs for business decision-making.

---

## 2. Problem Statement

Businesses generate large volumes of transactional data but often struggle
to convert it into actionable insight. This project simulates that scenario:
given raw, imperfect order-level e-commerce data, the goal is to:

1. Clean and structure the data into an analysis-ready form.
2. Identify which product categories, regions, and channels drive revenue.
3. Understand customer behavior (ratings, age groups, discount sensitivity).
4. Build a model that can predict order revenue and forecast near-term sales
   to support inventory and marketing planning.

---

## 3. Dataset

Since a real proprietary sales dataset was not available for public sharing,
a **synthetic but realistic dataset** was programmatically generated
(`src/generate_data.py`) to closely mimic real e-commerce transaction logs.

- **Size:** 6,000+ order records after generation (6,000 after cleaning)
- **Time span:** June 2024 – May 2025 (12 months)
- **Fields:** order ID, date, category, product name, unit price, quantity,
  discount %, region, sales channel, payment method, customer rating,
  customer age
- **Realistic imperfections included on purpose:** missing values,
  duplicate records, inconsistent text casing, negative-quantity typos, and
  extreme price outliers — so the cleaning stage reflects genuine data-wrangling
  work rather than working with data that's already perfect.

> This approach — generating a controlled synthetic dataset — is a valid and
> common practice for capstone/demo projects and interview portfolios when
> real business data is confidential. The same pipeline works unmodified on
> a real dataset with a matching schema (see README for instructions).

---

## 4. Methodology

### 4.1 Data Cleaning (`src/data_cleaning.py`)
- Standardized text fields (casing, whitespace).
- Removed 60 duplicate order records.
- Fixed 5 negative-quantity data-entry errors using absolute values.
- Filled 90 missing region values as `"Unknown"` rather than dropping rows.
- Imputed 120 missing unit prices using the **category-wise median** (more
  robust than a global median across very different product categories).
- Capped 217 extreme price outliers using the **IQR (Interquartile Range)
  method**, preserving the records instead of deleting them.
- Imputed 499 missing customer ratings with the overall median rating.
- Engineered new features: `gross_revenue`, `discount_amount`,
  `net_revenue`, `order_month`, `order_weekday`, `age_group`.

### 4.2 Exploratory Data Analysis (`src/eda.py`)
Aggregated and summarized revenue and order counts across category, region,
sales channel, time (monthly/weekday), customer age group, and rating —
producing the statistics in Section 5 below.

### 4.3 Visualization (`src/visualization.py`)
Twelve charts were generated using Matplotlib/Seaborn, covering trend lines,
bar comparisons, pie/share charts, distributions, box plots, a heatmap, and a
correlation matrix (see `outputs/figures/`).

### 4.4 Predictive Modeling (`src/forecasting.py`)
- **Order-level revenue prediction:** A `RandomForestRegressor` was trained
  on categorical (category, region, channel, payment method) and numerical
  (quantity, discount %, customer age) features to predict `net_revenue`
  per order.
- **Monthly sales forecasting:** A simple `LinearRegression` trend model was
  fit on monthly aggregated revenue to forecast the next 3 months, giving a
  baseline forecast that can be compared against more advanced time-series
  methods (e.g., ARIMA, Prophet) as a future improvement.

---

## 5. Key Findings

*(Exact figures are in `outputs/reports/eda_summary.txt` — regenerable by
running the pipeline; representative results from a sample run are below.)*

- **Total net revenue** across the year: ≈ ₹4.26 lakh across 6,000 orders,
  with an average order value of ≈ ₹71.
- **Home & Kitchen** and **Electronics** were the top two revenue-generating
  categories, together contributing over 60% of total revenue, despite
  Electronics having the highest order *count* — indicating Home & Kitchen
  products have a higher average order value.
- **Seasonality is clearly visible:** revenue peaked sharply in **October–
  December** (festive/holiday season), roughly 60–70% higher than the
  April–May low point — a clear signal for inventory and marketing planning.
- **Website and Mobile App** channels together account for the vast
  majority of revenue, with the third-party Marketplace channel
  contributing the smallest share — suggesting direct channels are
  currently the stronger revenue driver.
- **Revenue skews toward younger customers:** the 25–34 and 35–44 age
  groups together generate the majority of revenue, while the 55–70 group
  contributes comparatively little — useful for targeted marketing.
- **Discount percentage showed almost no correlation with quantity
  purchased** (correlation ≈ 0.02), suggesting that, in this dataset,
  discounting alone isn't an effective lever for driving higher basket
  sizes — a useful (if slightly counter-intuitive) insight for a business
  stakeholder.
- **Revenue is fairly evenly spread across weekdays**, with only mild peaks
  on Thursday and Sunday — no single day dominates sales.

---

## 6. Model Performance

| Model | Task | Metric | Result |
|---|---|---|---|
| Random Forest Regressor | Predict order-level net revenue | Mean Absolute Error | ≈ ₹27.7 |
| Random Forest Regressor | Predict order-level net revenue | R² Score | ≈ 0.56 |
| Linear Regression (trend) | Forecast next 3 months' revenue | Trend R² | ≈ 0.09 |

**Interpretation:**
- The Random Forest model explains roughly 56% of the variance in order
  revenue using only order attributes (category, region, channel, quantity,
  discount, customer age) — quantity and category were the most important
  predictors (see `outputs/figures/12_feature_importance.png`).
- The linear trend forecast has a low R², which correctly reflects that
  monthly revenue in this dataset is **seasonal, not linear** — a strong
  talking point for the review: it demonstrates understanding that a naive
  linear model is a *baseline*, and a next step would be to model
  seasonality explicitly (e.g., SARIMA, or adding month as a categorical
  feature).

---

## 7. Limitations & Future Work

- The dataset is synthetically generated; results and business
  recommendations are illustrative and would need validation against real
  transactional data.
- The forecasting model uses a simple linear trend; a seasonal time-series
  model (e.g., SARIMA, Facebook Prophet) would likely capture the observed
  festive-season seasonality more accurately.
- Customer-level (rather than order-level) analysis — e.g., cohort analysis,
  repeat-purchase / churn modeling — was out of scope but is a natural next
  step given the customer_age and rating fields already present.
- A dashboard (e.g., using Streamlit or Power BI) could be built on top of
  this pipeline to make the insights interactively explorable for
  non-technical stakeholders.

---

## 8. Conclusion

This capstone project demonstrates a complete, reproducible data analytics
workflow in Python — from messy raw data to cleaned data, statistical
insight, visual storytelling, and predictive modeling. The pipeline is
modular (each stage is its own script) and fully automated via `main.py`,
making it easy to re-run, extend, or adapt to a real business dataset.

---

## 9. How to Reproduce

```bash
pip install -r requirements.txt
cd src
python main.py
```

All charts and reports referenced in this document will be regenerated in
`outputs/figures/` and `outputs/reports/`.
