from trading_env import TradingEnv
from q_agent import QAgent
from state_discretizer import StateDiscretizer
from actions import Action
from data_loader import train, feature_builder, day_starts

# -------------------------
# Setup
# -------------------------
env = TradingEnv(train, feature_builder)

agent = QAgent(
    alpha=0.1,
    gamma=0.99,
    epsilon=0.0   # force greedy
)
agent.set_eval()

discretizer = StateDiscretizer(
    bins=[5, 5, 7, 5, 3, 3, 8]
)

# -------------------------
# Evaluation loop
# -------------------------
TOTAL_DAYS = 100
total_reward = 0.0
trade_counts = []

for day_start in day_starts[:TOTAL_DAYS]:
    state = discretizer.discretize(env.reset(day_start))
    done = False
    day_reward = 0.0
    trades = 0

    while not done:
        action = agent.act(state)
        next_state_raw, reward, done = env.step(action)

        if action in (Action.BUY, Action.SELL):
            trades += 1

        state = discretizer.discretize(next_state_raw)
        day_reward += reward

    trade_counts.append(trades)
    total_reward += day_reward

    print(f"Eval day | reward={day_reward:.6f} | trades={trades}")

# -------------------------
# Summary
# -------------------------
print("\n===== Q-AGENT EVALUATION =====")
print("Days evaluated:", TOTAL_DAYS)
print("Total reward:", total_reward)
print("Avg reward/day:", total_reward / TOTAL_DAYS)
print("Avg trades/day:", sum(trade_counts) / TOTAL_DAYS)
