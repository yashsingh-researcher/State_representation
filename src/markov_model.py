import numpy as np
import pandas as pd

def get_state(row):
    body = row["Close"] - row["Open"]
    rng = row["High"] - row["Low"]
    if rng == 0:
        return None

    direction = "UP" if body > 0 else "DOWN"
    ratio = abs(body) / rng

    if ratio < 0.25:
        size = "SMALL"
    elif ratio < 0.6:
        size = "MEDIUM"
    else:
        size = "LARGE"

    return f"{direction}_{size}"


def train_markov(df):
    df = df.copy()
    df["state"] = df.apply(get_state, axis=1)
    df = df.dropna().reset_index(drop=True)

    states = df["state"].unique()
    state_to_id = {s: i for i, s in enumerate(states)}
    id_to_state = {i: s for s, i in state_to_id.items()}

    df["state_id"] = df["state"].map(state_to_id)

    n = len(state_to_id)
    counts = np.zeros((n, n))
    ids = df["state_id"].values

    for i in range(len(ids) - 1):
        counts[ids[i], ids[i + 1]] += 1

    P = (counts + 1) / (counts.sum(axis=1, keepdims=True) + n)

    return P, state_to_id, id_to_state
