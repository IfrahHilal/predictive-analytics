# Predictive Analytics — Time-Series Forecasting

Forecast future trends using regression and exponential smoothing models applied to historical sales data.

## Features
- Data generation and preprocessing with feature engineering
- Four model types: Linear Regression, Polynomial Regression, Exponential Smoothing, Moving Average
- Model evaluation: MAE, RMSE, R²
- Visualisations: forecast plot with confidence interval, residual plot, model comparison chart

## Project structure
```
predictive-analytics/
├── data/
│   └── generate_data.py       # synthetic dataset generator
├── notebooks/
│   └── predictive_analysis.ipynb
├── src/
│   ├── preprocess.py          # data cleaning & feature engineering
│   ├── models.py              # regression & time-series models
│   └── evaluate.py            # metrics & plotting
├── outputs/                   # saved charts (auto-created)
├── main.py                    # end-to-end pipeline runner
├── requirements.txt
└── README.md
```

## Quick start

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/predictive-analytics.git
cd predictive-analytics

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full pipeline
python main.py

# 5. Or explore interactively
jupyter notebook notebooks/predictive_analysis.ipynb
```

## Outputs
After running `main.py` two charts are saved to `outputs/`:
- `forecast_plot.png` — historical data, fitted model, forecast + 95% CI, residuals
- `model_comparison.png` — all four models overlaid on one chart

## Models

| Model | Description |
|---|---|
| Linear regression | Trend + sin/cos seasonal encoding |
| Polynomial (deg 2) | Quadratic fit on time index |
| Exponential smoothing | Holt-Winters additive (auto-optimised) |
| Moving average | 4-period rolling mean |

## Metrics explained
- **MAE** — mean absolute error (lower = better)
- **RMSE** — root mean squared error, penalises large errors more
- **R²** — proportion of variance explained (1.0 = perfect)
