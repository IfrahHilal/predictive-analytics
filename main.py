"""
main.py — Run full predictive analytics pipeline end-to-end.
Usage:  python main.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

print("=" * 55)
print(" STEP 1 — Generating historical data")
print("=" * 55)
exec(open("data/generate_data.py").read())

print("\n" + "=" * 55)
print(" STEP 2 — Loading and preprocessing")
print("=" * 55)
from src.preprocess import load_and_clean
df = load_and_clean("data/sales_data.csv")

print("\n" + "=" * 55)
print(" STEP 3 — Fitting models")
print("=" * 55)
from src.models import (fit_linear, fit_polynomial,
                        fit_exponential_smoothing,
                        moving_average, forecast_linear,
                        forecast_exp_smoothing)

lin_model,  X_lin  = fit_linear(df)
poly_model, X_poly = fit_polynomial(df, degree=2)
fitted_es, level, trend_es = fit_exponential_smoothing(df["sales"])

fitted_lin  = lin_model.predict(X_lin)
fitted_poly = poly_model.predict(X_poly)
fitted_ma   = moving_average(df["sales"], window=4)

print("\n" + "=" * 55)
print(" STEP 4 — Model evaluation")
print("=" * 55)
from src.evaluate import compute_metrics, plot_predictions, plot_model_comparison

compute_metrics(df["sales"], fitted_lin,  "Linear regression")
compute_metrics(df["sales"], fitted_poly, "Polynomial regression")
compute_metrics(df["sales"], fitted_es,   "Exponential smoothing")
compute_metrics(df["sales"], fitted_ma,   "Moving average")

print("\n" + "=" * 55)
print(" STEP 5 — Forecasting next 6 periods")
print("=" * 55)
horizon      = 6
future_dates = pd.date_range(df["date"].max(), periods=horizon + 1, freq="MS")[1:]
forecast_vals = forecast_linear(df, lin_model, horizon)

print("\nForecast table (Linear regression):")
print(f"  {'Period':<12} {'Forecast ($K)':>14}")
print("  " + "-" * 28)
for d, v in zip(future_dates, forecast_vals):
    print(f"  {d.strftime('%b %Y'):<12} {v:>14.2f}")

print("\n" + "=" * 55)
print(" STEP 6 — Saving charts to outputs/")
print("=" * 55)
plot_predictions(df, fitted_lin, forecast_vals, future_dates,
                 title="Sales Forecast — Linear Regression")

plot_model_comparison(df, {
    "Linear":           fitted_lin,
    "Polynomial":       fitted_poly,
    "Exp. smoothing":   fitted_es,
    "Moving avg":       fitted_ma,
})

print("\n✓ Pipeline complete. Check the outputs/ folder for charts.")
