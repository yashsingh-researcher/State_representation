import numpy as np
from actions import Action


class TradingEnv:
    def __init__(self, data, feature_builder, capital=1_000_000, max_position_value=500_000):
        self.fb = feature_builder
        self.capital = capital
        self.initial_capital = capital
        self.max_position_value = max_position_value

        # ---------- PRE-EXTRACT ARRAYS (SPEED) ----------
        self.close = data["Close"].values
        self.dates = data["Date"].values
        # -----------------------------------------------

    def reset(self, start_idx):
        self.idx = start_idx
        self.position = 0.0  # Now a float for position size
        self.entry_price = 0.0
        self.trades_left = 10
        self.current_day = self.dates[start_idx]
        self.capital = self.initial_capital  # Reset capital

        # NEW: Track holding duration and recent rewards
        self.holding_steps = 0
        self.recent_rewards = []

        return self._get_state()

    def _get_state(self):
        return self.fb.get_features(
            idx=self.idx,
            position=np.sign(self.position),  # Pass direction (-1, 0, 1)
            trades_left=self.trades_left,
            current_capital=self.capital  # Pass capital for risk features
        )

    def step(self, action):
        COST = 1e-4
        HOLD_PENALTY = -1e-6
        TIME_PENALTY = -2e-6
        SPREAD = 1e-4  # base spread
        SLIPPAGE_MULT = 0.5

        reward = 0.0
        done = False

        price = self.close[self.idx]
        row = self.fb.data.iloc[self.idx]

        # ---------- SANITIZE ACTIONS ----------
        if action == Action.BUY and self.position != 0:
            action = Action.HOLD
        elif action == Action.SELL and self.position != 0:
            action = Action.HOLD
        elif action == Action.EXIT and self.position == 0:
            action = Action.HOLD

        # ---------- CALCULATE EXECUTION PRICE ----------
        exec_price = price
        if action in (Action.BUY, Action.SELL):
            direction = 1 if action == Action.BUY else -1

            # Spread cost (always paid crossing bid-ask)
            spread_cost = SPREAD * price * direction

            # Slippage (market impact, scaled by volatility)
            atr = row["atr"]
            slip = 0.0
            if atr > 0:
                slip = SLIPPAGE_MULT * atr * direction

            exec_price = price + spread_cost + slip

        # ---------- AUTO PARTIAL EXIT (SCALE OUT AT +1R) ----------
        # This happens BEFORE manual exits, allows taking partial profits
        if self.position != 0 and row["atr"] > 0:
            # Calculate current R-multiple
            r_mult = ((price - self.entry_price) * np.sign(self.position)) / row["atr"]

            # Scale out 50% of position at +1R if position size allows
            if r_mult > 1.0 and abs(self.position) > 1:
                scale_out = 0.5
                exit_size = scale_out * abs(self.position)

                # Calculate PnL for the scaled-out portion
                pnl = exit_size * (price - self.entry_price) * np.sign(self.position)
                reward += pnl / self.capital
                self.capital += pnl

                # Reduce position by scale_out %
                self.position *= (1 - scale_out)

                # Small cost for partial exit
                reward -= COST * 0.5  # Half cost since it's partial

        # ---------- EXECUTE ----------
        if action == Action.BUY and self.position == 0 and self.trades_left > 0:
            # Dynamic position sizing
            atr = row["atr"]
            size = 1.0

            if atr > 0:
                risk_per_trade = 0.005 * self.capital  # 0.5% risk per trade
                size = min(self.max_position_value, risk_per_trade / atr)

            size = max(1.0, size)  # Safety floor

            self.position = size  # Positive size = long
            self.entry_price = exec_price
            self.trades_left -= 1
            reward -= COST

            # Notify feature builder of entry
            self.fb.on_position_entry(self.idx, position_direction=1)

        elif action == Action.SELL and self.position == 0 and self.trades_left > 0:
            # Dynamic position sizing
            atr = row["atr"]
            size = 1.0

            if atr > 0:
                risk_per_trade = 0.005 * self.capital  # 0.5% risk per trade
                size = min(self.max_position_value, risk_per_trade / atr)

            size = max(1.0, size)  # Safety floor

            self.position = -size  # Negative size = short
            self.entry_price = exec_price
            self.trades_left -= 1
            reward -= COST

            # Notify feature builder of entry
            self.fb.on_position_entry(self.idx, position_direction=-1)

        elif action == Action.EXIT and self.position != 0:
            # Exit also suffers spread + slippage
            exit_direction = -1 if self.position > 0 else 1
            exit_spread = SPREAD * price * exit_direction
            atr = row["atr"]
            exit_slip = 0.0
            if atr > 0:
                exit_slip = SLIPPAGE_MULT * atr * exit_direction
            exit_price = price + exit_spread + exit_slip

            # PnL with position sizing
            pnl = (exit_price - self.entry_price) * self.position
            reward += pnl / self.capital
            self.capital += pnl  # Update capital
            reward -= COST

            # Notify feature builder of exit
            self.fb.on_position_exit(self.idx, exit_price=exit_price)

            self.position = 0.0
            self.holding_steps = 0  # Reset holding counter

        # ---------- POSITION HOLDING TRACKING ----------
        if self.position != 0:
            self.holding_steps += 1
            reward += TIME_PENALTY

        # ---------- SHAPING ----------
        if action == Action.HOLD and self.position == 0:
            reward += HOLD_PENALTY

        # ---------- TRACK EXPECTANCY ----------
        # Store recent rewards for performance tracking
        self.recent_rewards.append(reward)
        if len(self.recent_rewards) > 50:
            self.recent_rewards.pop(0)

        # ---------- ADVANCE ----------
        self.idx += 1

        if self.idx >= len(self.close) - 1:
            done = True
            return self._get_state(), reward, done

        # ---------- END OF DAY ----------
        if self.dates[self.idx] != self.current_day:
            if self.position != 0:
                # End-of-day exit at close price (no additional slippage modeling here)
                eod_price = self.close[self.idx - 1]

                # PnL with position sizing
                pnl = (eod_price - self.entry_price) * self.position
                reward += pnl / self.capital
                self.capital += pnl  # Update capital
                reward -= COST

                # Notify feature builder of exit
                self.fb.on_position_exit(self.idx - 1, exit_price=eod_price)

                self.position = 0.0
                self.holding_steps = 0  # Reset holding counter

            self.current_day = self.dates[self.idx]
            done = True

        # Update feature builder's capital state for risk features
        self.fb.update_capital_state(self.capital)

        return self._get_state(), reward, done