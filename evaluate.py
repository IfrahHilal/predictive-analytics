import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os


def compute_metrics(y_true, y_pred, label="Model"):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "R2": round(r2, 4)}
    print(f"\n{label} metrics:")
    for k, v in metrics.items():
        print(f"  {k:>5} = {v}")
    return metrics


def plot_predictions(df, fitted, forecast_vals, future_dates,
                     title="Sales Forecast", save_path="outputs/forecast_plot.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98)

    # ── Forecast panel ──────────────────────────────────────
    ax = axes[0]
    ax.plot(df["date"], df["sales"],  label="Historical data",
            color="#378ADD", linewidth=1.8, zorder=3)
    ax.plot(df["date"], fitted,       label="Fitted model",
            color="#D85A30", linewidth=1.5, linestyle="--", zorder=4)
    ax.plot(future_dates, forecast_vals, label="Forecast",
            color="#1D9E75", linewidth=2, marker="o", markersize=5, zorder=5)

    ci = np.std(np.array(df["sales"].values) - np.array(fitted)) * 1.96
    ax.fill_between(future_dates,
                    np.array(forecast_vals) - ci,
                    np.array(forecast_vals) + ci,
                    alpha=0.18, color="#1D9E75", label="95% confidence interval")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.set_ylabel("Sales ($K)", fontsize=11)
    ax.set_title("Historical data + model fit + forecast", fontsize=11)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)

    # ── Residuals panel ──────────────────────────────────────
    ax2 = axes[1]
    residuals = np.array(df["sales"].values) - np.array(fitted)
    colors = ["#378ADD" if r >= 0 else "#D85A30" for r in residuals]
    ax2.bar(df["date"], residuals, color=colors, width=20, label="Residuals", zorder=3)
    ax2.axhline(0, color="black", linewidth=0.9, zorder=4)
    ax2.set_ylabel("Residual", fontsize=11)
    ax2.set_title("Residual plot (actual − fitted)", fontsize=11)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nChart saved → {save_path}")
    plt.close()


def plot_model_comparison(df, predictions_dict, save_path="outputs/model_comparison.png"):
    """Plot multiple model fits on one chart."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    colors = {"Linear": "#378ADD", "Polynomial": "#D85A30",
              "Exp. smoothing": "#1D9E75", "Moving avg": "#BA7517"}

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(df["date"], df["sales"], label="Historical",
            color="black", linewidth=1.5, zorder=5, alpha=0.6)

    for name, preds in predictions_dict.items():
        ax.plot(df["date"], preds, label=name,
                color=colors.get(name, "gray"), linewidth=1.8, linestyle="--")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.set_ylabel("Sales ($K)", fontsize=11)
    ax.set_title("Model comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Comparison chart saved → {save_path}")
    plt.close()
