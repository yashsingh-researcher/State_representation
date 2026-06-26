import json
import os
import time
from datetime import datetime

LOG_PATH = "checkpoints/training_log.json"
MAX_EPOCHS = 3000


def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}m"
    else:
        return f"{seconds / 3600:.1f}h"


def print_header():
    print("\n" + "=" * 80)
    print(" " * 25 + "🔥 DQN TRAINING MONITOR 🔥")
    print("=" * 80)


def print_progress_bar(current, total, bar_length=40):
    filled = int(bar_length * current / total)
    bar = "█" * filled + "░" * (bar_length - filled)
    pct = 100 * current / total
    return f"[{bar}] {pct:.1f}%"


def get_trend(values, window=5):
    if len(values) < window * 2:
        return "→"
    recent = values[-window:]
    older = values[-window * 2:-window]
    diff = (sum(recent) / window) - (sum(older) / window)
    if diff > 0.001:
        return "↑↑"
    if diff > 0.0001:
        return "↑"
    if diff < -0.001:
        return "↓↓"
    if diff < -0.0001:
        return "↓"
    return "→"


last_epoch = -1
start_time = None

all_rewards = []
all_losses = []
all_val_rewards = []
all_trades = []  # ✅ NEW

print_header()
print(f"\nMonitoring: {LOG_PATH}")
print("Updates every 5 seconds | Ctrl+C to stop\n")

try:
    while True:
        if os.path.exists(LOG_PATH):
            try:
                with open(LOG_PATH, "r") as f:
                    log = json.load(f)

                if log:
                    latest = log[-1]
                    epoch = latest.get("epoch", -1)

                    if epoch != last_epoch:
                        last_epoch = epoch

                        reward = latest.get("avg_reward", 0)
                        loss = latest.get("loss", 0)
                        epsilon = latest.get("epsilon", 0)
                        buf_size = latest.get("buffer", 0)
                        val_reward = latest.get("val_reward", None)
                        trades = latest.get("log_trades", 0)  # ✅ NEW

                        all_rewards.append(reward)
                        all_losses.append(loss)
                        all_trades.append(trades)  # ✅ NEW

                        if val_reward is not None:
                            all_val_rewards.append(val_reward)

                        os.system("cls" if os.name == "nt" else "clear")
                        print_header()

                        print(f"\n📊 PROGRESS: Epoch {epoch}/{MAX_EPOCHS}")
                        print(print_progress_bar(epoch, MAX_EPOCHS))

                        print("\n🎯 CURRENT METRICS:")
                        print(f"   Avg Reward:  {reward:+.6f} {get_trend(all_rewards)}")
                        print(f"   Loss:        {loss:.6f} {get_trend(all_losses)}")
                        print(f"   Epsilon:     {epsilon:.4f}")
                        print(f"   Buffer:      {buf_size:,}")
                        print(f"   Trades:      {trades} {get_trend(all_trades)}")  # ✅ NEW
                        print(f"   Trades/env:  {trades / 32:.2f}")  # adjust if needed

                        if len(all_rewards) >= 10:
                            last10 = all_rewards[-10:]
                            print("\n📈 STATISTICS:")
                            print(f"   Last 10 avg: {sum(last10) / 10:+.6f}")
                            print(f"   Best:       {max(all_rewards):+.6f}")
                            print(f"   Worst:      {min(all_rewards):+.6f}")

                        if all_val_rewards:
                            print("\n🎓 VALIDATION:")
                            print(f"   Latest: {all_val_rewards[-1]:+.6f} {get_trend(all_val_rewards, 3)}")
                            print(f"   Best:   {max(all_val_rewards):+.6f}")

                        if start_time is None:
                            start_time = time.time()

                        elapsed = time.time() - start_time
                        if epoch > 0:
                            speed = elapsed / epoch
                            eta = speed * (MAX_EPOCHS - epoch)
                            print("\n⏱️ TIME:")
                            print(f"   Elapsed: {format_time(elapsed)}")
                            print(f"   ETA:     {format_time(eta)}")
                            print(f"   Speed:   {speed:.1f}s/epoch")

                        print("\n🏥 HEALTH:")
                        if reward > 0:
                            print("   ✅ Profitable")
                        elif reward > -0.05:
                            print("   ⚠️ Slightly negative")
                        else:
                            print("   ❌ Losing")

                        print("\n" + "=" * 80)
                        print(f"Last update: {datetime.now().strftime('%H:%M:%S')} | Next in 5s")
                        print("=" * 80)

            except json.JSONDecodeError:
                print("⏳ Waiting for valid log...")
            except Exception as e:
                print(f"⚠️  Log error: {e}")
        else:
            print("⏳ Waiting for training to start...")

        time.sleep(5)

except KeyboardInterrupt:
    print("\nMonitor stopped.")