import pandas as pd

train = pd.read_csv('../data/datacandles.csv')

train["Date"] = pd.to_datetime(train["Date"], dayfirst=True).dt.date
train["Time"] = pd.to_datetime(train["Time"], format="%H:%M:%S").dt.time

train = train.sort_values(["Date", "Time"]).reset_index(drop=True)
bad_high = train["High"] < train[["Open", "Close", "Low"]].max(axis=1)
bad_low  = train["Low"]  > train[["Open", "Close", "High"]].min(axis=1)
dup = train.duplicated(subset=["Date", "Time"])
train["ret"] = train["Close"].pct_change()
train["next_ret"] = train["ret"].shift(-1)
train = train.dropna().reset_index(drop=True)
train = train.dropna().reset_index(drop=True)
day_starts = train.groupby("Date").head(1).index.tolist()




# ---- PHASE 2.1: Define Markov state from one candle ----

def get_state(row):
    # candle body
    body = row["Close"] - row["Open"]

    # full candle range
    rng = row["High"] - row["Low"]

    # protect against bad candles
    if rng == 0:
        return None

    # direction of candle
    direction = "UP" if body > 0 else "DOWN"

    # normalized body size
    ratio = abs(body) / rng

    # discretize body size
    if ratio < 0.25:
        size = "SMALL"
    elif ratio < 0.6:
        size = "MEDIUM"
    else:
        size = "LARGE"

    # final Markov state
    return f"{direction}_{size}"
train["state"] = train.apply(get_state, axis=1)
train = train.dropna().reset_index(drop=True)

state_counts = train["state"].value_counts(normalize=True)

# ---- Encode states to integers ----

states = train["state"].unique()

state_to_id = {s: i for i, s in enumerate(states)}
id_to_state = {i: s for s, i in state_to_id.items()}

train["state_id"] = train["state"].map(state_to_id)


up_states = [i for s, i in state_to_id.items() if s.startswith("UP")]
down_states = [i for s, i in state_to_id.items() if s.startswith("DOWN")]



#________________________________________________________Phase2.5______________________________________________________
split = int(0.7 * len(train))

train_set = train.iloc[:split]
test_set  = train.iloc[split:]


import numpy as np

n_states = len(state_to_id)
counts = np.zeros((n_states, n_states))

train_ids = train_set["state_id"].values

for i in range(len(train_ids) - 1):
    counts[train_ids[i], train_ids[i + 1]] += 1

P_train = (counts + 1) / (counts.sum(axis=1, keepdims=True) + n_states)



results = []

for state, sid in state_to_id.items():
    mask = test_set["state_id"] == sid

    avg_ret = test_set.loc[mask, "next_ret"].mean()
    winrate = (test_set.loc[mask, "next_ret"] > 0).mean()
    freq = mask.mean()

    results.append((state, avg_ret, winrate, freq))



results_df = pd.DataFrame(
    results,
    columns=["state", "avg_return", "winrate", "frequency"]
).sort_values("avg_return", ascending=False)

from markov_features import MarkovFeatureEngine

engine = MarkovFeatureEngine(P_train, state_to_id)

current_state = train["state"].iloc[-1]
features = engine.get_features(current_state)

print(current_state)
print(features)


from feature_builder import FeatureBuilder

feature_builder = FeatureBuilder(
    data=train,
    markov_engine=engine
)

features = feature_builder.get_features(
    idx=1000,
    position=0,
    trades_left=10
)

print(features)


#____________________________________________________________________________________________________#

from trading_env import TradingEnv
from feature_builder import FeatureBuilder

# feature_builder = FeatureBuilder(train, engine)
# env = TradingEnv(train, feature_builder)
#
# state = env.reset()
# total_reward = 0.0
# done = False
#
# while not done:
#     state, reward, done = env.step(0)
#     total_reward += reward
#
# print("Total reward (do nothing):", total_reward)

# import random
#
# env = TradingEnv(train, feature_builder)
#
# state = env.reset()
# total_reward = 0.0
# done = False
#
# while not done:
#     action = random.choice([0, 1, 2, 3])
#     state, reward, done = env.step(action)
#     total_reward += reward
#
# print("Total reward (random agent):", total_reward)

# env = TradingEnv(train, feature_builder)

# for start_idx in day_starts[:3]:  # just 3 days
#     state = env.reset(start_idx)
#     done = False
#     steps = 0
#
#     while not done:
#         from actions import Action
#
#         state, reward, done = env.step(Action.HOLD)
#         # HOLD
#         steps += 1
#
#     print("Day finished in steps:", steps)
# env = TradingEnv(train, feature_builder)


f = feature_builder.get_features(
    idx=1000,
    position=0,
    trades_left=10
)

print(f)
print(f.shape)
print(np.isnan(f).any())

