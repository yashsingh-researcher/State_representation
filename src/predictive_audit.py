import pandas as pd
import numpy as np

df = pd.read_parquet("nifty_89_features.parquet")

# =====================================================
# Future return target
# =====================================================

df["future_ret"] = (
    df["Close"].shift(-1) - df["Close"]
) / df["Close"]

feature_cols = [f"f_{i}" for i in range(89)]

results = []

for col in feature_cols:

    corr = df[col].corr(df["future_ret"])

    results.append({
        "feature": col,
        "corr_future_return": corr,
        "abs_corr": abs(corr)
    })

results = pd.DataFrame(results)

results = results.sort_values(
    "abs_corr",
    ascending=False
)

print("\nTOP 25 FEATURES")
print(results.head(25))

results.to_csv(
    "feature_predictive_power.csv",
    index=False
)

print("\nSaved feature_predictive_power.csv")