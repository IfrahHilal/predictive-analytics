import pandas as pd
import numpy as np
import os

np.random.seed(42)
months = pd.date_range(start="2022-01-01", periods=36, freq="MS")
trend = np.linspace(100, 220, 36)
seasonal = 20 * np.sin(2 * np.pi * np.arange(36) / 12)
noise = np.random.normal(0, 8, 36)

df = pd.DataFrame({
    "date": months,
    "sales": (trend + seasonal + noise).round(2)
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/sales_data.csv", index=False)
print("Data saved to data/sales_data.csv")
print(df.head(10).to_string(index=False))
