# Reading the sales forecast

[Start with the report](docs/project_report.md) · [Pipeline](src/main.py) · [Generated artifacts](outputs/)

The project answers two different questions. A random forest estimates revenue for one synthetic order. A time trend extrapolates aggregate revenue for three months. Their scores answer different questions.

| Measure | Interpretation |
| --- | --- |
| 6,000 cleaned orders | Check for duplicates and compare raw and cleaned row counts in [data](data/) |
| ₹426,280.26 net revenue | Dividing by 6,000 yields ₹71.05 per order after rounding |
| ₹27.68 test MAE | Average absolute prediction error per order |
| 0.562 test R² | Order-level performance on the test split |
| 9.2% of historical variation explained | Weak evidence for using the monthly trend in planning |

## Reproduce

Activate a virtual environment, run `python -m pip install -r requirements.txt` at the repository root, then run `cd src` and `python -X utf8 main.py`. Use a fresh clone because the pipeline regenerates outputs.

A useful follow-up is to compare the monthly trend against carrying forward the last observed month, using only earlier months for training at each step. The sample is synthetic and covers one year, so it cannot establish recurring annual seasonality.
