import pandas as pd
import numpy as np


def load_and_clean(path):
    """Load CSV, clean it, and engineer time-series features."""
    df = pd.read_csv(path, parse_dates=["date"])

    # Drop nulls and invalid rows
    df = df.dropna()
    df = df[df["sales"] > 0].reset_index(drop=True)

    # Feature engineering
    df["month"]  = df["date"].dt.month
    df["year"]   = df["date"].dt.year
    df["t"]      = np.arange(len(df))                        # numeric time index
    df["sin12"]  = np.sin(2 * np.pi * df["month"] / 12)     # annual seasonality
    df["cos12"]  = np.cos(2 * np.pi * df["month"] / 12)

    print(f"Loaded {len(df)} rows from '{path}'")
    return df
