from trading_env import TradingEnv
from actions import Action
from data_pipeline import load_environment_objects
import random

# -------------------------
# Load everything properly
# -------------------------
train, feature_builder, day_starts = load_environment_objects()

env = TradingEnv(train, feature_builder)

total_reward = 0.0

from rule_agent import RuleBasedAgent

agent = RuleBasedAgent()
env = TradingEnv(train, feature_builder)

total_reward = 0.0

for day_start in day_starts[:50]:
    state = env.reset(day_start)
    done = False
    day_reward = 0.0
    steps = 0

    while not done:
        action = agent.act(state)
        state, reward, done = env.step(action)
        day_reward += reward
        steps += 1

    print(f"Rule agent | steps={steps} | reward={day_reward:.6f}")
    total_reward += day_reward

print("Total rule-agent reward:", total_reward)
