import os
import torch
import numpy as np
import json
from datetime import datetime

from vec_trading_env import VecTradingEnv
from dqn_agent import DEVICE
from data_loader import train, feature_builder, day_starts
from actions import Action
from ppo_agent import PPOAgent

STATE_DIM = 52
ACTION_DIM = len(Action)

BATCH_ENVS = 32
ROLLOUT_STEPS = 256
EPOCHS = 3000

CKPT_DIR = "checkpoints"
LOG_PATH = os.path.join(CKPT_DIR, "training_log.json")
os.makedirs(CKPT_DIR, exist_ok=True)

np.random.seed(42)
split = int(0.8 * len(day_starts))
train_days = day_starts[:split]
val_days = day_starts[split:]

env = VecTradingEnv(train, feature_builder)

agent = PPOAgent(
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
)

log = []

def evaluate(agent, env, days):
    days = np.random.choice(days, size=min(30, len(days)), replace=False)
    states = env.reset(days)
    done = np.zeros(len(days), bool)
    total = 0.0

    while not done.all():
        actions = []
        for i in range(len(days)):
            a, _, _ = agent.act(states[i], env.get_action_mask(i))
            actions.append(a)
        states, rewards, dones = env.step(np.array(actions))
        total += rewards.sum()
        done |= dones

    return total / len(days)

for epoch in range(EPOCHS):
    start = datetime.now()

    batch_days = np.random.choice(train_days, size=BATCH_ENVS, replace=False)
    states = env.reset(batch_days)

    obs, acts, logps, rews, vals, dones = [], [], [], [], [], []

    for _ in range(ROLLOUT_STEPS):
        actions = []
        step_logps = []
        step_vals = []

        for i in range(BATCH_ENVS):
            a, lp, v = agent.act(states[i], env.get_action_mask(i))
            actions.append(a)
            step_logps.append(lp)
            step_vals.append(v)

        next_states, rewards, done = env.step(np.array(actions))

        obs.append(states)
        acts.append(actions)
        logps.append(step_logps)
        rews.append(rewards)
        vals.append(step_vals)
        dones.append(done)

        states = next_states

    # bootstrap from final state
    final_vals = []
    for i in range(BATCH_ENVS):
        _, v = agent.net(
            torch.tensor(states[i], dtype=torch.float32, device=DEVICE).unsqueeze(0)
        )
        final_vals.append(v.item())
    vals.append(final_vals)

    obs = np.array(obs).reshape(-1, STATE_DIM)
    acts = np.array(acts).reshape(-1)
    logps = np.array(logps).reshape(-1)
    rews = np.array(rews).reshape(-1)
    dones = np.array(dones).reshape(-1)
    vals = np.array(vals).reshape(-1)

    advs, rets = agent.compute_gae(rews, vals, dones)

    agent.update((obs, acts, logps, rets, advs))

    avg_reward = rews.mean()

    entry = {
        "epoch": epoch,
        "avg_reward": float(avg_reward),
        "time": (datetime.now() - start).total_seconds()
    }

    if epoch % 25 == 0 and epoch > 0:
        val = evaluate(agent, env, val_days)
        entry["val_reward"] = float(val)
        print(f"Epoch {epoch} | Val {val:.4f}")

    log.append(entry)

    if epoch % 10 == 0:
        print(f"Epoch {epoch} | R={avg_reward:.3f}")

        with open(LOG_PATH, "w") as f:
            json.dump(log, f, indent=2)
