import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline


def fit_linear(df):
    X = df[["t", "sin12", "cos12"]]
    y = df["sales"]
    model = LinearRegression().fit(X, y)
    print(f"Linear model  R² = {model.score(X, y):.4f}")
    return model, X


def fit_polynomial(df, degree=2):
    X = df[["t"]]
    y = df["sales"]
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X, y)
    preds = model.predict(X)
    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    print(f"Poly model (deg {degree})  R² = {1 - ss_res / ss_tot:.4f}")
    return model, X


def fit_exponential_smoothing(series, alpha=0.3, beta=0.1):
    """Double exponential smoothing (Holt's linear) — pure numpy."""
    data = np.array(series, dtype=float)
    n = len(data)
    level = np.zeros(n)
    trend = np.zeros(n)
    fitted = np.zeros(n)
    level[0] = data[0]
    trend[0] = data[1] - data[0] if n > 1 else 0.0
    for i in range(1, n):
        prev_l, prev_t = level[i - 1], trend[i - 1]
        level[i] = alpha * data[i] + (1 - alpha) * (prev_l + prev_t)
        trend[i] = beta * (level[i] - prev_l) + (1 - beta) * prev_t
        fitted[i] = level[i] + trend[i]
    fitted[0] = level[0] + trend[0]
    print("Exp. smoothing fitted (Holt's linear, alpha=0.3, beta=0.1)")
    return fitted, level, trend


def moving_average(series, window=4):
    return pd.Series(series).rolling(window=window, min_periods=1).mean().values


def forecast_linear(df, model, horizon=6):
    last_t = df["t"].max()
    future_t = np.arange(last_t + 1, last_t + 1 + horizon)
    future_months = [(df["month"].iloc[-1] + i - 1) % 12 + 1 for i in range(1, horizon + 1)]
    future_X = pd.DataFrame({
        "t":     future_t,
        "sin12": np.sin(2 * np.pi * np.array(future_months) / 12),
        "cos12": np.cos(2 * np.pi * np.array(future_months) / 12),
    })
    return model.predict(future_X)


def forecast_exp_smoothing(level, trend, horizon=6):
    last_l, last_t = level[-1], trend[-1]
    return np.array([last_l + h * last_t for h in range(1, horizon + 1)])
