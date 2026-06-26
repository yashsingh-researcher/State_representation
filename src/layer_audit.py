import pandas as pd
import numpy as np

df = pd.read_parquet("nifty_89_features.parquet")

# =====================================================
# Layer Definitions
# =====================================================

layers = {
    "Core": [f"f_{i}" for i in range(52)],
    "Pattern": [f"f_{i}" for i in range(52, 71)],
    "Markov_Extras": [f"f_{i}" for i in range(71, 77)],
    "Structure": [f"f_{i}" for i in range(77, 89)],
}

print("\n" + "="*80)
print("LAYER INFORMATION AUDIT")
print("="*80)

for layer_name, cols in layers.items():

    layer_df = df[cols]

    variances = layer_df.var()

    avg_variance = variances.mean()

    near_constant = (variances < 1e-4).sum()

    corr = layer_df.corr().abs()

    # remove diagonal
    np.fill_diagonal(corr.values, np.nan)

    avg_corr = np.nanmean(corr.values)

    print(f"\n{layer_name}")
    print("-"*40)
    print(f"Features: {len(cols)}")
    print(f"Average Variance: {avg_variance:.6f}")
    print(f"Near-Constant Features: {near_constant}")
    print(f"Average |Correlation|: {avg_corr:.4f}")

# =====================================================
# Global Ranking
# =====================================================

print("\n" + "="*80)
print("MOST VARIABLE FEATURES")
print("="*80)

feature_cols = [f"f_{i}" for i in range(89)]

variances = df[feature_cols].var()

top_var = variances.sort_values(ascending=False).head(10)

print(top_var)

print("\n" + "="*80)
print("LEAST VARIABLE FEATURES")
print("="*80)

bottom_var = variances.sort_values().head(20)

print(bottom_var)

# =====================================================
# Save Summary
# =====================================================

summary_rows = []

for layer_name, cols in layers.items():

    layer_df = df[cols]

    variances = layer_df.var()

    corr = layer_df.corr().abs()
    np.fill_diagonal(corr.values, np.nan)

    summary_rows.append({
        "layer": layer_name,
        "num_features": len(cols),
        "avg_variance": variances.mean(),
        "near_constant_features": (variances < 1e-4).sum(),
        "avg_abs_corr": np.nanmean(corr.values)
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv("layer_audit_summary.csv", index=False)

print("\nSaved: layer_audit_summary.csv")