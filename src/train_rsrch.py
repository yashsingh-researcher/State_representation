import os
import torch
import numpy as np
import json
from datetime import datetime

from vec_trading_env import VecTradingEnv
from dqn_agent import DQNAgent, DEVICE
from replay_buffer import ReplayBuffer
from actions import Action

from data_loader import train, day_starts
from raw_feature_builder import RawFeatureBuilder

feature_builder = RawFeatureBuilder(train)

# =====================================================
# CONFIG
# =====================================================
sample_state = feature_builder.get_features(
    env_id=0,
    idx=100,
    position=0,
    trades_left=15,
    current_capital=100000
)

STATE_DIM = len(sample_state)

print("STATE_DIM =", STATE_DIM)
ACTION_DIM = len(Action)

BATCH_ENVS = 32
BATCH_SIZE = 512
REPLAY_CAP = 1_000_000
SOFT_UPDATE_FREQ = 10

EPOCHS = 200
EPS_START = 1.0
EPS_DECAY = 0.998
EPS_MIN = 0.05

LR_INITIAL = 1e-3
LR_DECAY = 0.99998

CQL_ALPHA = 0.05

EXPERIMENT_NAME = "raw_baselinev4_555"

CKPT_DIR = os.path.join(
    "checkpoints",
    EXPERIMENT_NAME
)
CKPT_PATH = os.path.join(CKPT_DIR, "dqn_latest.pt")
BUFFER_PATH = os.path.join(CKPT_DIR, "replay_buffer.npz")
LOG_PATH = os.path.join(CKPT_DIR, "training_log.json")
BEST_MODEL_PATH = os.path.join(CKPT_DIR, "dqn_best.pt")

os.makedirs(CKPT_DIR, exist_ok=True)

# =====================================================
# DATA SPLIT
# =====================================================
np.random.seed(555)

n = len(day_starts)

train_days = day_starts[:int(0.6 * n)]
val_days   = day_starts[int(0.6 * n):int(0.8 * n)]
test_days  = day_starts[int(0.8 * n):]

print(f"Training days: {len(train_days)}")
print(f"Validation days: {len(val_days)}")
print(f"Test days: {len(test_days)}")
print("\nSTATE DIM:", STATE_DIM)
print(
    "Train:",
    train.loc[train_days[0], "Date"],
    "->",
    train.loc[train_days[-1], "Date"]
)

print(
    "Val:",
    train.loc[val_days[0], "Date"],
    "->",
    train.loc[val_days[-1], "Date"]
)

print(
    "Test:",
    train.loc[test_days[0], "Date"],
    "->",
    train.loc[test_days[-1], "Date"]
)

# =====================================================
# SETUP
# =====================================================
env = VecTradingEnv(train, feature_builder)

agent = DQNAgent(
    state_dim=STATE_DIM,
    action_dim=ACTION_DIM,
    lr=LR_INITIAL,
    gamma=0.99,
    cql_alpha=CQL_ALPHA
)

buffer = ReplayBuffer(REPLAY_CAP, n_step=3, gamma=0.99)

# =====================================================
# RESUME
# =====================================================
start_epoch = 0
epsilon = EPS_START
best_val_reward = -float("inf")
training_log = []

if False:
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    agent.policy_net.load_state_dict(ckpt["policy"])
    agent.target_net.load_state_dict(ckpt["target"])
    agent.optimizer.load_state_dict(ckpt["optimizer"])
    epsilon = ckpt["epsilon"]
    start_epoch = ckpt["epoch"] + 1
    best_val_reward = ckpt.get("best_val_reward", -float("inf"))
    print(f"✅ Resumed from epoch {start_epoch}")

    if os.path.exists(BUFFER_PATH):
        data = np.load(BUFFER_PATH, allow_pickle=True)
        buffer.buffer = data["buffer"].tolist()
        buffer.priorities = data["priorities"].tolist()
        buffer.pos = int(data["pos"])
        print(f"✅ Loaded replay buffer: {len(buffer)}")

# =====================================================
# VALIDATION
# =====================================================
def evaluate(agent, env, days):
    agent.policy_net.eval()
    days = days[:100]
    states = env.reset(days)
    done = np.zeros(len(days), dtype=bool)
    total = 0

    with torch.no_grad():
        while not done.all():
            actions = np.array([agent.act(states[i], env.get_action_mask(i), 0.0) for i in range(len(days))])
            states, rewards, dones = env.step(actions)
            done |= dones
            total += rewards.sum()

    agent.policy_net.train()
    return total / len(days)

# =====================================================
# TRAIN
# =====================================================
reward_scale = 1.0
reward_decay = 0.999
step_count = 0
patience = 75
no_improve = 0

for epoch in range(start_epoch, EPOCHS):
    t0 = datetime.now()
    total_reward = 0
    losses, qs = [], []

    batch_days = np.random.choice(train_days, size=BATCH_ENVS, replace=False)
    states = env.reset(batch_days)
    done = np.zeros(BATCH_ENVS, dtype=bool)

    while not done.all():
        actions = np.array([agent.act(states[i], env.get_action_mask(i), epsilon) for i in range(BATCH_ENVS)])
        next_states, rewards, dones = env.step(actions)

        # ---- Running reward normalization (safe)
        rewards = np.clip(rewards, -1.0, 1.0)   # hard clip to prevent loss explosion

        for i in range(BATCH_ENVS):
            buffer.push(states[i], actions[i], rewards[i], next_states[i], dones[i], epoch)

        states = next_states
        done |= dones
        total_reward += rewards.sum()
        step_count += 1

        if len(buffer) >= BATCH_SIZE:
            s,a,r,ns,d,idx,w = buffer.sample(BATCH_SIZE)
            loss_info = agent.update((s,a,r,ns,d), w)
            losses.append(loss_info["loss"])
            qs.append(loss_info["q_mean"])
            buffer.update_priorities(idx, loss_info["td_errors"])

        if step_count % SOFT_UPDATE_FREQ == 0:
            agent.sync_target(tau=0.005)

    epsilon = max(EPS_MIN, epsilon * EPS_DECAY)

    for g in agent.optimizer.param_groups:
        g["lr"] *= LR_DECAY

    avg_reward = total_reward / BATCH_ENVS
    log = {
        "epoch": epoch,
        "avg_reward": float(avg_reward),
        "loss": float(np.mean(losses)) if losses else 0,
        "q": float(np.mean(qs)) if qs else 0,
        "epsilon": float(epsilon),
        "buffer": len(buffer),
        "log_trades": int(env.trade_count.sum()),
        "time": (datetime.now() - t0).total_seconds()
    }

    if epoch % 25 == 0 and epoch > 0:
        val = evaluate(agent, env, val_days)
        log["val_reward"] = float(val)
        print(f"\nEpoch {epoch} | Val {val:.4f}")

        if val > best_val_reward:
            best_val_reward = val
            no_improve = 0
            torch.save(agent.policy_net.state_dict(), BEST_MODEL_PATH)
        else:
            no_improve += 25

        if no_improve >= patience:
            print("🛑 Early stopping")
            break

    training_log.append(log)

    env.trade_count[:] = 0

    if epoch % 10 == 0:
        print(f"Epoch {epoch} | R={avg_reward:.3f} | Q={log['q']:.3f} | ε={epsilon:.3f}")

        torch.save({
            "policy": agent.policy_net.state_dict(),
            "target": agent.target_net.state_dict(),
            "optimizer": agent.optimizer.state_dict(),
            "epoch": epoch,
            "epsilon": epsilon,
            "best_val_reward": best_val_reward
        }, CKPT_PATH)

        np.savez_compressed(
            BUFFER_PATH,
            buffer=np.array(buffer.buffer, dtype=object),
            priorities=np.array(buffer.priorities),
            pos=buffer.pos
        )

        with open(LOG_PATH, "w") as f:
            json.dump(training_log, f, indent=2)

print("Training finished.")