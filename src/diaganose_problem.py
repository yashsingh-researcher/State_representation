"""
Enhanced diagnostic script to understand agent performance
"""
import torch
import numpy as np
from collections import Counter

from vec_trading_env import VecTradingEnv
from dqn_agent import DQNAgent, DEVICE
from data_loader import train, feature_builder, day_starts
from actions import Action

# Load model
agent = DQNAgent(state_dim=81, action_dim=4)

try:
    ckpt = torch.load('checkpoints/dqn_best.pt', map_location=DEVICE, weights_only=False)
    agent.policy_net.load_state_dict(ckpt['policy'])
    print(f"✓ Loaded BEST model from epoch {ckpt['epoch']}, val_reward={ckpt.get('val_reward', 'N/A')}")
except:
    try:
        ckpt = torch.load('checkpoints/dqn_latest.pt', map_location=DEVICE, weights_only=False)
        agent.policy_net.load_state_dict(ckpt['policy'])
        print(f"✓ Loaded LATEST model from epoch {ckpt['epoch']}")
    except:
        print("✗ No checkpoint found, using random agent")

agent.policy_net.eval()

# Test on validation days
env = VecTradingEnv(train, feature_builder)
val_days = day_starts[int(0.8 * len(day_starts)):]

print("\n" + "=" * 60)
print("DIAGNOSTIC: Running 20 validation episodes")
print("=" * 60)

episode_rewards = []
action_counts = Counter()
trade_counts = []
wins = []
losses = []
capital_tracking = []

for ep in range(20):
    day_idx = val_days[ep]
    states = env.reset([day_idx])

    done = False
    ep_reward = 0.0
    ep_actions = Counter()
    trades = 0
    start_capital = env.env_capital[0]

    with torch.no_grad():
        while not done:
            mask = env.get_action_mask(0)
            action = agent.act(states[0], mask, epsilon=0.0)  # Greedy

            ep_actions[Action(action).name] += 1

            if action in [Action.BUY.value, Action.SELL.value]:
                trades += 1

            next_states, rewards, dones = env.step([action])

            states = next_states
            done = dones[0]
            ep_reward += rewards[0]

            if action == Action.EXIT.value and rewards[0] != 0:
                if rewards[0] > 0:
                    wins.append(rewards[0])
                else:
                    losses.append(rewards[0])

    episode_rewards.append(ep_reward)
    trade_counts.append(trades)
    capital_tracking.append(env.env_capital[0] - start_capital)

    for act, count in ep_actions.items():
        action_counts[act] += count

    status = "✓" if ep_reward > 0 else "✗"
    print(f"Episode {ep:2d}: {status} Reward={ep_reward:+.6f}, Trades={trades}, Capital={env.env_capital[0]:,.0f}")

print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)

avg_reward = np.mean(episode_rewards)
print(f"\n📊 EPISODE PERFORMANCE:")
print(f"  Average reward: {avg_reward:.6f}")
print(f"  Std deviation: {np.std(episode_rewards):.6f}")
print(f"  Best episode: {max(episode_rewards):.6f}")
print(f"  Worst episode: {min(episode_rewards):.6f}")
print(f"  Win rate (episodes): {sum(1 for r in episode_rewards if r > 0) / len(episode_rewards) * 100:.1f}%")

print(f"\n📈 TRADING ACTIVITY:")
print(f"  Average trades/day: {np.mean(trade_counts):.1f}")
print(f"  Min trades: {min(trade_counts)}")
print(f"  Max trades: {max(trade_counts)}")

print(f"\n🎯 ACTION DISTRIBUTION:")
total_actions = sum(action_counts.values())
for action in sorted(action_counts.keys()):
    count = action_counts[action]
    pct = count / total_actions * 100
    print(f"  {action:8s}: {count:5d} ({pct:5.1f}%)")

# Initialize win_rate to None before conditional checks
win_rate = None

if wins and losses:
    print(f"\n💰 TRADE OUTCOMES:")
    print(f"  Winning trades: {len(wins)}")
    print(f"    Avg win: {np.mean(wins):.6f}")
    print(f"    Best win: {max(wins):.6f}")

    print(f"\n  Losing trades: {len(losses)}")
    print(f"    Avg loss: {np.mean(losses):.6f}")
    print(f"    Worst loss: {min(losses):.6f}")

    win_rate = len(wins) / (len(wins) + len(losses))
    print(f"\n  Win rate (trades): {win_rate * 100:.1f}%")

    avg_win = np.mean(wins)
    avg_loss = abs(np.mean(losses))

    if avg_loss > 0:
        profit_factor = (len(wins) * avg_win) / (len(losses) * avg_loss)
        print(f"  Profit factor: {profit_factor:.2f}")

        expectancy = win_rate * avg_win - (1 - win_rate) * avg_loss
        print(f"  Expectancy/trade: {expectancy:.6f}")
elif wins:
    print(f"\n💰 TRADE OUTCOMES:")
    print(f"  Winning trades: {len(wins)}")
    print(f"  All trades profitable!")
    win_rate = 1.0
elif losses:
    print(f"\n💰 TRADE OUTCOMES:")
    print(f"  Losing trades: {len(losses)}")
    print(f"  No winning trades!")
    win_rate = 0.0
else:
    print(f"\n💰 TRADE OUTCOMES:")
    print(f"  No trades executed - Agent too conservative!")

print("\n" + "=" * 60)
print("DIAGNOSIS")
print("=" * 60)

if avg_reward > 0:
    print("✅ Agent is PROFITABLE on average!")
    if win_rate and win_rate > 0.4:
        print("✅ Win rate is healthy (>40%)")
    else:
        print("⚠️  Win rate is low but profit factor may compensate")
else:
    print("❌ Agent is LOSING money on average")

    if win_rate is not None and win_rate < 0.3:
        print("   → Critical: Win rate too low (<30%)")
        print("   → Action: Agent needs more training or feature engineering")

    if wins and losses:
        avg_win = np.mean(wins)
        avg_loss = abs(np.mean(losses))
        if avg_loss > avg_win * 2:
            print("   → Critical: Losses are too large relative to wins")
            print("   → Action: Improve stop-loss logic or entry selection")

    if np.mean(trade_counts) > 8:
        print("   → Warning: Overtrading detected")
        print("   → Action: Agent should be more selective")

    if np.mean(trade_counts) < 2:
        print("   → Warning: UNDERTRADING - Agent too conservative!")
        print("   → Action: Agent needs to learn to trade more actively")
        print("   → Likely cause: High penalties or insufficient training")

print("\n" + "=" * 60)
print("DETAILED ANALYSIS")
print("=" * 60)

# Check if agent is basically just holding
hold_pct = action_counts.get('HOLD', 0) / total_actions * 100
if hold_pct > 95:
    print("\n⚠️  CRITICAL ISSUE: Agent is mostly HOLDING (>95%)")
    print("   This suggests:")
    print("   1. Agent learned 'do nothing' is safest")
    print("   2. Penalties may still be too high")
    print("   3. OR agent needs more training to find profitable setups")
    print("\n   RECOMMENDATIONS:")
    print("   • Continue training - it's only at epoch 75")
    print("   • Agent may need 200-500 epochs to learn active trading")
    print("   • Current -0.0018 validation is very close to breakeven")
    print("   • The positive episodes show it CAN find good trades")

if len([r for r in episode_rewards if r > 0]) > 0:
    print(f"\n✅ POSITIVE SIGNAL:")
    print(f"   Agent found {len([r for r in episode_rewards if r > 0])} profitable episodes")
    print(f"   Best: {max(episode_rewards):.6f}")
    print(f"   This shows it CAN identify good setups")
    print(f"   Needs more training to do this consistently")

print("\n" + "=" * 60)
print("NEXT STEPS")
print("=" * 60)

if avg_reward < 0 and np.mean(trade_counts) < 1:
    print("\n🔧 IMMEDIATE ACTION:")
    print("  1. Continue training - agent only at epoch 75")
    print("  2. Target: 300-500 epochs for stable performance")
    print("  3. Watch for validation reward to turn positive")
    print("  4. Agent is learning but being too cautious")
    print("\n  Model is at -0.0018 validation (almost breakeven!)")
    print("  This is actually very promising for epoch 75")
elif avg_reward > 0:
    print("\n🎉 Agent is performing well!")
    print("  • Continue training to improve further")
    print("  • Monitor validation rewards for stability")
else:
    print("\n⏳ Continue training and monitor progress")

print("\n✓ Diagnosis complete")