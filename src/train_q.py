from trading_env import TradingEnv
from q_agent import QAgent
from state_discretizer import StateDiscretizer
from actions import Action
from collections import Counter

from data_loader import train, feature_builder, day_starts

# -------------------------
# Setup
# -------------------------
env = TradingEnv(train, feature_builder)

agent = QAgent(
    alpha=0.1,
    gamma=0.99,
    epsilon=1.0,      # start exploratory
    eps_min=0.05,
    eps_decay=0.995
)

discretizer = StateDiscretizer(
    bins=[5, 5, 7, 5, 3, 3, 8, 5]
)

# -------------------------
# Training loop
# -------------------------
EPOCHS = 10

for epoch in range(EPOCHS):
    total_reward = 0.0
    action_counter = Counter()

    for day_start in day_starts:
        state = discretizer.discretize(env.reset(day_start))
        done = False

        while not done:
            action = agent.act(state)          # already Action
            action_counter[action] += 1

            next_state_raw, reward, done = env.step(action)
            next_state = discretizer.discretize(next_state_raw)

            agent.update(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward

    agent.decay_epsilon()

    print(
        f"Epoch {epoch} | "
        f"reward={total_reward:.6f} | "
        f"eps={agent.epsilon:.3f}"
    )
    print("Action distribution:", action_counter)
