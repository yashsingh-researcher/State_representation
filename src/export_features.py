import pandas as pd
import numpy as np
import time

from data_loader import train, feature_builder

print(f"Dataset rows: {len(train):,}")

rows = []

feature_builder.reset_all_states()

start_time = time.time()

for idx in range(len(train)):

    if idx % 10000 == 0:
        elapsed = time.time() - start_time
        print(
            f"Processed {idx:,}/{len(train):,} "
            f"({100*idx/len(train):.2f}%) "
            f"| Elapsed: {elapsed/60:.1f} min"
        )

    features = feature_builder.get_features(
        env_id=0,
        idx=idx,
        position=0,
        trades_left=15,
        current_capital=100000
    )

    if len(features) != 89:
        raise ValueError(
            f"Feature length mismatch at row {idx}: "
            f"expected 89, got {len(features)}"
        )

    row = {
        "Date": train.iloc[idx]["Date"],
        "Time": str(train.iloc[idx]["Time"]),
        "Open": train.iloc[idx]["Open"],
        "High": train.iloc[idx]["High"],
        "Low": train.iloc[idx]["Low"],
        "Close": train.iloc[idx]["Close"],
    }

    for j in range(89):
        row[f"f_{j}"] = float(features[j])

    rows.append(row)

print("Creating DataFrame...")

df = pd.DataFrame(rows)

print("\nDataset Summary")
print("=" * 50)
print("Shape:", df.shape)
print(
    "Memory (MB):",
    round(df.memory_usage(deep=True).sum() / 1024**2, 2)
)
print(
    "Total NaNs:",
    int(df.isna().sum().sum())
)

print("\nWriting parquet...")

df.to_parquet(
    "nifty_89_features.parquet",
    engine="pyarrow",
    compression="snappy",
    index=False
)

print("\nSUCCESS")
print("Saved: nifty_89_features.parquet")
print("Final shape:", df.shape)