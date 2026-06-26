import pandas as pd
import numpy as np

df = pd.read_parquet("nifty_89_features.parquet")

feature_cols = [c for c in df.columns if c.startswith("f_")]

audit = pd.DataFrame({
    "feature": feature_cols,
    "mean": [df[c].mean() for c in feature_cols],
    "std": [df[c].std() for c in feature_cols],
    "min": [df[c].min() for c in feature_cols],
    "max": [df[c].max() for c in feature_cols],
    "zero_pct": [(df[c] == 0).mean()*100 for c in feature_cols]
})

audit = audit.sort_values("std")

print(audit.head(20))
print("\n")
print(audit.tail(20))
feature_map = pd.read_csv("RL_Trading_89_Features.csv")
print(feature_map.head(89))
audit.to_csv("feature_audit.csv", index=False)