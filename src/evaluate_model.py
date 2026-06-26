import torch
import numpy as np
import pandas as pd

from vec_trading_env import VecTradingEnv
from dqn_agent import DQNAgent, DEVICE
from actions import Action
from vecrsrch import VecTradingEnv
from data_loader import train, day_starts, feature_builder
from raw_feature_builder import RawFeatureBuilder
feature_builder = RawFeatureBuilder(train)
#VecTradingEnv = VecTradingEnv

# =====================================================
# CONFIG
# =====================================================

MODEL_PATH = "checkpoints/raw_baselinev4_555/dqn_best.pt"

STATE_DIM = len(
    feature_builder.get_features(
        env_id=0,
        idx=100,
        position=0,
        trades_left=15,
        current_capital=100000
    )
)

ACTION_DIM = len(Action)

# =====================================================
# TEST SPLIT
# =====================================================

n = len(day_starts)

train_days = day_starts[:int(0.6 * n)]
val_days   = day_starts[int(0.6 * n):int(0.8 * n)]
test_days  = day_starts[int(0.8 * n):]

print(f"Test days: {len(test_days)}")

# =====================================================
# LOAD MODEL
# =====================================================

agent = DQNAgent(
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
    lr=1e-3,
    gamma=0.99,
    cql_alpha=0.05
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

agent.policy_net.load_state_dict(state_dict)

agent.policy_net.eval()

# =====================================================
# ENV
# =====================================================

env = VecTradingEnv(
    train,
    feature_builder
)

# =====================================================
# EVALUATION
# =====================================================

all_rewards = []
all_capitals = []
all_trades = []

for start in range(0, len(test_days), 32):

    batch_days = test_days[start:start + 32]

    states = env.reset(batch_days)

    done = np.zeros(len(batch_days), dtype=bool)

    total_reward = 0.0

    while not done.all():

        actions = np.array([
            agent.act(
                states[i],
                env.get_action_mask(i),
                0.0
            )
            for i in range(len(batch_days))
        ])

        states, rewards, dones = env.step(actions)

        done |= dones

        total_reward += rewards.sum()

    all_rewards.append(total_reward)

    all_capitals.extend(env.env_capital.tolist())

    all_trades.append(env.trade_count.sum())

# =====================================================
# RESULTS
# =====================================================

avg_reward = np.mean(all_rewards)

avg_capital = np.mean(all_capitals)

total_return_pct = (
    avg_capital / env.initial_capital - 1
) * 100

total_trades = np.sum(all_trades)
gross = env.total_gross_pnl

costs = env.total_costs

net = gross - costs

total_trades = env.wins + env.losses

win_rate = (
    env.wins / total_trades
    if total_trades > 0 else 0
)

avg_win = (
    env.win_amount / env.wins
    if env.wins > 0 else 0
)

avg_loss = (
    env.loss_amount / env.losses
    if env.losses > 0 else 0
)

profit_factor = (
    env.win_amount / env.loss_amount
    if env.loss_amount > 0 else 999
)

print("\n==============================")
print("TEST RESULTS")
print("==============================")

print(f"Average Reward: {avg_reward:.6f}")
print(f"Average Final Capital: {avg_capital:,.2f}")
print(f"Average Return (%): {total_return_pct:.2f}")
print(f"Trades Taken: {total_trades}")
print("\n==== TRADE STATS ====")

print(f"Gross PnL: {gross:,.2f}")

print(f"Costs: {costs:,.2f}")

print(f"Net PnL: {net:,.2f}")

print(f"Win Rate: {win_rate:.2%}")

print(f"Avg Win: {avg_win:,.2f}")

print(f"Avg Loss: {avg_loss:,.2f}")

print(f"Profit Factor: {profit_factor:.3f}")