import pandas as pd
import numpy as np

from enhanced_markov import EnhancedMarkovEngine, build_transition_matrix, get_markov_state
from pattern_engine import PatternEngine
from market_structure import MarketStructureEngine
from feature_builder import FeatureBuilder

# -------------------------
# Load data
# -------------------------
train = pd.read_csv("../data/datacandles.csv")

train["Date"] = pd.to_datetime(train["Date"], dayfirst=True).dt.date
train["Time"] = pd.to_datetime(train["Time"], format="%H:%M:%S").dt.time

train = train.sort_values(["Date", "Time"]).reset_index(drop=True)

# -------------------------
# Core indicators (GLOBAL)
# -------------------------

hl = train["High"] - train["Low"]
hc = (train["High"] - train["Close"].shift()).abs()
lc = (train["Low"] - train["Close"].shift()).abs()

tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
train["atr"] = tr.rolling(14).mean()

train["ret"] = train["Close"].pct_change()
train["next_ret"] = train["ret"].shift(-1)
train = train.dropna().reset_index(drop=True)

# -------------------------
# Markov states
# -------------------------

train["state"] = train.apply(get_markov_state, axis=1)  # now includes DOJI state
train = train.dropna().reset_index(drop=True)
# Alias for FeatureBuilder compatibility
train["markov_state"] = train["state"]

# -------------------------
# Markov transition matrix
# -------------------------
P, state_to_id, id_to_state = build_transition_matrix(train)
engine = EnhancedMarkovEngine(P, state_to_id)

# -------------------------
# Pattern + Market Structure engines
# -------------------------
pattern_engine          = PatternEngine(train)
market_structure_engine = MarketStructureEngine(train)

# -------------------------
# Feature builder
# -------------------------
feature_builder = FeatureBuilder(
    data=train,
    markov_engine=engine,
    pattern_engine=pattern_engine,
    market_structure_engine=market_structure_engine,
)

# -------------------------
# Day starts (episode boundaries)
# -------------------------
day_starts = train.groupby("Date").head(1).index.tolist()