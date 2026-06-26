import numpy as np
import pandas as pd


class FeatureBuilder:
    """
    Vectorized feature builder that maintains independent state for N parallel environments.
    Each environment gets its own trade tracking, performance metrics, and capital state.

    Now accepts two additional engines:
        pattern_engine         : PatternEngine instance (pattern_engine.py)
        market_structure_engine: MarketStructureEngine instance (market_structure.py)

    Feature vector is 89 dimensions (up from 52):
        0-51   : original features (unchanged)
        52-70  : pattern engine (19 features)
        71-76  : enhanced Markov extras (6 features — p_down, p_up_2step, state t1/t2/t3, pattern_p_up)
        77-88  : market structure (12 features)
    Total: 89 features
    """

    def __init__(
            self,
            data,
            markov_engine,
            pattern_engine=None,
            market_structure_engine=None,
            max_parallel_envs=64,
            ma_window=50,
            atr_window=14,
            sr_window=50,
            range_window=40
    ):
        self.data = data.reset_index(drop=True)
        self.markov = markov_engine
        self.pattern = pattern_engine
        self.market_structure = market_structure_engine

        self.ma_window = ma_window
        self.atr_window = atr_window
        self.sr_window = sr_window
        self.range_window = range_window
        self.REGIME_WINDOW = 30

        # Indian market timing
        self.MARKET_OPEN_MIN = 9 * 60 + 15
        self.MARKET_CLOSE_MIN = 15 * 60 + 30
        self.MARKET_MINUTES = 375
        self.OPEN_WINDOW_MIN = 30
        self.CLOSE_WINDOW_MIN = 30

        # =====================================================
        # VECTORIZED STATE - One slot per parallel environment
        # =====================================================
        self.max_envs = max_parallel_envs

        # Capital tracking (per environment)
        self.peak_capital = np.zeros(max_parallel_envs, dtype=np.float32)
        self.current_capital = np.zeros(max_parallel_envs, dtype=np.float32)

        # Trade state (per environment)
        self.entry_price = np.zeros(max_parallel_envs, dtype=np.float32)
        self.entry_idx = np.full(max_parallel_envs, -1, dtype=np.int32)
        self.position_held = np.zeros(max_parallel_envs, dtype=np.int8)  # +1, -1, or 0
        self.best_excursion = np.zeros(max_parallel_envs, dtype=np.float32)

        # Performance tracking (per environment)
        self.recent_win_rate = np.full(max_parallel_envs, 0.5, dtype=np.float32)
        self.recent_expectancy = np.zeros(max_parallel_envs, dtype=np.float32)
        self.trade_count = np.zeros(max_parallel_envs, dtype=np.int32)
        self.win_rate_alpha = 0.1  # EMA smoothing factor

        self._precompute_indicators()

    # =====================================================
    # Precompute indicators (unchanged)
    # =====================================================
    def _precompute_indicators(self):
        # Moving Average
        self.data["ma"] = self.data["Close"].rolling(self.ma_window).mean()

        # ATR
        # hl = self.data["High"] - self.data["Low"]
        # hc = (self.data["High"] - self.data["Close"].shift()).abs()
        # lc = (self.data["Low"] - self.data["Close"].shift()).abs()
        # tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        # self.data["atr"] = tr.rolling(self.atr_window).mean()

        # ATR expansion
        self.data["atr_prev"] = self.data["atr"].shift(5)

        # Support / Resistance
        self.data["support"] = self.data["Low"].rolling(self.sr_window).min()
        self.data["resistance"] = self.data["High"].rolling(self.sr_window).max()

        # Range High / Low
        self.data["range_high"] = self.data["High"].rolling(self.range_window).max()
        self.data["range_low"] = self.data["Low"].rolling(self.range_window).min()

        # Supply / Demand
        for col in ["demand_low", "demand_high", "supply_low", "supply_high"]:
            self.data[col] = np.nan

        self._detect_supply_demand()

    # =====================================================
    # Supply / Demand detection (unchanged)
    # =====================================================
    def _detect_supply_demand(self):
        last_demand = None
        last_supply = None

        for i in range(1, len(self.data)):
            row = self.data.iloc[i]
            rng = row["High"] - row["Low"]
            if rng == 0:
                continue

            body = abs(row["Close"] - row["Open"])
            body_ratio = body / rng

            if row["Close"] > row["Open"] and body_ratio > 0.65:
                last_demand = (row["Low"], row["Open"])

            if row["Close"] < row["Open"] and body_ratio > 0.65:
                last_supply = (row["Open"], row["High"])

            if last_demand:
                self.data.at[i, "demand_low"] = last_demand[0]
                self.data.at[i, "demand_high"] = last_demand[1]

            if last_supply:
                self.data.at[i, "supply_low"] = last_supply[0]
                self.data.at[i, "supply_high"] = last_supply[1]

    # =====================================================
    # Helper: Risk/Reward calculation (unchanged)
    # =====================================================
    def _calculate_risk_reward(self, idx, position):
        row = self.data.iloc[idx]
        close = row["Close"]
        atr = row["atr"]

        if atr == 0 or np.isnan(atr):
            return 0.0, 0.0

        risk_distance = 0.0
        reward_distance = 0.0

        if position > 0:  # Long
            stop = row["support"] if not np.isnan(row["support"]) else close - 2 * atr
            if not np.isnan(row["demand_low"]):
                stop = max(stop, row["demand_low"])
            risk_distance = (close - stop) / atr

            target = row["resistance"] if not np.isnan(row["resistance"]) else close + 3 * atr
            if not np.isnan(row["supply_low"]):
                target = min(target, row["supply_low"])
            reward_distance = (target - close) / atr

        elif position < 0:  # Short
            stop = row["resistance"] if not np.isnan(row["resistance"]) else close + 2 * atr
            if not np.isnan(row["supply_high"]):
                stop = min(stop, row["supply_high"])
            risk_distance = (stop - close) / atr

            target = row["support"] if not np.isnan(row["support"]) else close - 3 * atr
            if not np.isnan(row["demand_high"]):
                target = max(target, row["demand_high"])
            reward_distance = (close - target) / atr

        risk_distance = max(0.5, min(risk_distance, 5.0))
        reward_distance = max(0.5, min(reward_distance, 10.0))

        return risk_distance, reward_distance

    # =====================================================
    # VECTORIZED TRADE TRACKING
    # =====================================================
    def on_position_entry(self, env_id, idx, position_direction):
        """
        Call when environment env_id enters a position.
        env_id: integer index of the environment (0 to max_envs-1)
        idx: data index where entry occurred
        position_direction: +1 for long, -1 for short
        """
        if env_id >= self.max_envs:
            raise ValueError(f"env_id {env_id} exceeds max_envs {self.max_envs}")

        row = self.data.iloc[idx]
        self.entry_price[env_id] = row["Close"]
        self.entry_idx[env_id] = idx
        self.position_held[env_id] = position_direction
        self.best_excursion[env_id] = 0.0

    def on_position_exit(self, env_id, idx, exit_price=None):
        """
        Call when environment env_id exits a position.
        Records trade outcome and updates performance metrics.
        """
        if env_id >= self.max_envs:
            raise ValueError(f"env_id {env_id} exceeds max_envs {self.max_envs}")

        if self.entry_price[env_id] == 0 or self.entry_idx[env_id] < 0:
            return  # No position to exit

        row = self.data.iloc[idx]
        exit_price = exit_price if exit_price is not None else row["Close"]

        # Calculate R-multiple
        entry_idx_val = self.entry_idx[env_id]
        risk_to_invalidation, _ = self._calculate_risk_reward(
            entry_idx_val,
            self.position_held[env_id]
        )
        entry_atr = self.data.iloc[entry_idx_val]["atr"]

        r_multiple = 0.0
        if entry_atr > 0 and risk_to_invalidation > 0:
            pnl = (exit_price - self.entry_price[env_id]) * self.position_held[env_id]
            risk_amount = risk_to_invalidation * entry_atr
            r_multiple = pnl / risk_amount if risk_amount > 0 else 0.0

        # Duration
        duration = idx - entry_idx_val
        won = r_multiple > 0

        # Update performance metrics
        self._update_performance_metrics(env_id, r_multiple, won)

        # Reset position state
        self.entry_price[env_id] = 0.0
        self.entry_idx[env_id] = -1
        self.position_held[env_id] = 0
        self.best_excursion[env_id] = 0.0

    def _update_performance_metrics(self, env_id, r_multiple, won):
        """Update exponential moving averages for win rate and expectancy"""
        alpha = self.win_rate_alpha

        # Update win rate EMA
        win_signal = 1.0 if won else 0.0
        self.recent_win_rate[env_id] = (
                alpha * win_signal + (1 - alpha) * self.recent_win_rate[env_id]
        )

        # Update expectancy EMA
        self.recent_expectancy[env_id] = (
                alpha * r_multiple + (1 - alpha) * self.recent_expectancy[env_id]
        )

        # Increment trade counter
        self.trade_count[env_id] += 1

    def _calculate_trade_quality_features(self, env_id, idx):
        """
        Calculate features 46-51 based on current trade state.
        env_id: which environment to compute for
        """
        row = self.data.iloc[idx]

        # Feature 46: unrealized_r_multiple
        unrealized_r_multiple = 0.0
        if self.position_held[env_id] != 0 and self.entry_price[env_id] > 0:
            entry_idx_val = self.entry_idx[env_id]
            if entry_idx_val >= 0:
                risk_to_invalidation, _ = self._calculate_risk_reward(
                    entry_idx_val,
                    self.position_held[env_id]
                )
                entry_atr = self.data.iloc[entry_idx_val]["atr"]

                if entry_atr > 0 and risk_to_invalidation > 0:
                    current_pnl = (
                            (row["Close"] - self.entry_price[env_id]) *
                            self.position_held[env_id]
                    )
                    risk_amount = risk_to_invalidation * entry_atr
                    unrealized_r_multiple = current_pnl / risk_amount if risk_amount > 0 else 0.0

        # Feature 47: favorable_excursion
        favorable_excursion = 0.0
        if (self.position_held[env_id] != 0 and
                self.entry_price[env_id] > 0 and
                self.entry_idx[env_id] >= 0):

            entry_idx_val = self.entry_idx[env_id]
            entry_atr = self.data.iloc[entry_idx_val]["atr"]

            if entry_atr > 0:
                if self.position_held[env_id] > 0:  # Long
                    current_excursion = (row["High"] - self.entry_price[env_id]) / entry_atr
                else:  # Short
                    current_excursion = (self.entry_price[env_id] - row["Low"]) / entry_atr

                self.best_excursion[env_id] = max(
                    self.best_excursion[env_id],
                    current_excursion
                )
                favorable_excursion = self.best_excursion[env_id]

        # Feature 48: time_in_trade_norm
        time_in_trade_norm = 0.0
        if self.position_held[env_id] != 0 and self.entry_idx[env_id] >= 0:
            bars_held = idx - self.entry_idx[env_id]
            time_in_trade_norm = np.tanh(bars_held / 50.0)

        # Feature 49: recent_expectancy
        recent_expectancy = self.recent_expectancy[env_id]

        # Feature 50: win_rate_ema
        win_rate_ema = self.recent_win_rate[env_id]

        # Feature 51: edge_strength
        edge_strength = 0.0
        if self.trade_count[env_id] >= 5:  # Need minimum sample
            edge_raw = (win_rate_ema - 0.5) * recent_expectancy
            edge_strength = np.tanh(edge_raw)

        return {
            'unrealized_r_multiple': unrealized_r_multiple,
            'favorable_excursion': favorable_excursion,
            'time_in_trade_norm': time_in_trade_norm,
            'recent_expectancy': recent_expectancy,
            'win_rate_ema': win_rate_ema,
            'edge_strength': edge_strength
        }

    # =====================================================
    # Capital state management (vectorized)
    # =====================================================
    def update_capital_state(self, env_id, current_capital):
        """Update capital tracking for drawdown calculation"""
        if env_id >= self.max_envs:
            raise ValueError(f"env_id {env_id} exceeds max_envs {self.max_envs}")

        self.current_capital[env_id] = current_capital
        if current_capital > self.peak_capital[env_id]:
            self.peak_capital[env_id] = current_capital

    def reset_episode_state(self, env_id):
        """
        Call at the start of each new episode/day for environment env_id.
        Resets trade-specific state but keeps learning history.
        """
        if env_id >= self.max_envs:
            raise ValueError(f"env_id {env_id} exceeds max_envs {self.max_envs}")

        self.entry_price[env_id] = 0.0
        self.entry_idx[env_id] = -1
        self.position_held[env_id] = 0
        self.best_excursion[env_id] = 0.0
        # Note: We keep recent_win_rate, recent_expectancy, trade_count
        # as these represent learned performance across episodes

        # Reset Markov state history for this env
        if hasattr(self.markov, "reset_env"):
            self.markov.reset_env(env_id)

    def reset_all_states(self):
        """Reset all environment states (useful at training start)"""
        self.peak_capital.fill(0.0)
        self.current_capital.fill(0.0)
        self.entry_price.fill(0.0)
        self.entry_idx.fill(-1)
        self.position_held.fill(0)
        self.best_excursion.fill(0.0)
        self.recent_win_rate.fill(0.5)
        self.recent_expectancy.fill(0.0)
        self.trade_count.fill(0)

    # =====================================================
    # Feature extraction (vectorized)
    # =====================================================
    def get_features(self, env_id, idx, position, trades_left, current_capital=None):
        """
        Extract 52-dimensional feature vector for environment env_id at data index idx.

        Args:
            env_id: which parallel environment (0 to max_envs-1)
            idx: index into self.data
            position: current position direction (-1, 0, +1)
            trades_left: remaining trades allowed
            current_capital: current capital (optional, for capital tracking)
        """
        if env_id >= self.max_envs:
            raise ValueError(f"env_id {env_id} exceeds max_envs {self.max_envs}")

        row = self.data.iloc[idx]

        # Update capital if provided
        if current_capital is not None:
            self.update_capital_state(env_id, current_capital)

        # ------------------ Markov ------------------
        # Get pattern signals first so Markov can use them
        pattern_feats = None
        if self.pattern is not None:
            pattern_feats = self.pattern.get_features(idx)

        # Enhanced Markov: pass env_id and pattern signals
        if hasattr(self.markov, "get_features"):
            mk = self.markov.get_features(
                row["markov_state"] if "markov_state" in row.index else row["state"],
                env_id=env_id,
                pattern_signals=pattern_feats
            )
        else:
            mk = self.markov.get_features(row["state"])

        p_up    = mk["markov_p_up"]
        entropy = mk["markov_entropy"]

        # ------------------ Trend / Vol ------------------
        trend_strength = 0.0
        volatility = 0.0
        if row["atr"] > 0 and not np.isnan(row["ma"]):
            trend_strength = (row["Close"] - row["ma"]) / row["atr"]
            volatility = row["atr"] / row["Close"]

        # ------------------ Time ------------------
        minute = row["Time"].hour * 60 + row["Time"].minute
        minute_of_day = np.clip(
            (minute - self.MARKET_OPEN_MIN) / self.MARKET_MINUTES,
            0.0, 1.0
        )

        # ------------------ Candlesticks ------------------
        open_, high, low, close = row["Open"], row["High"], row["Low"], row["Close"]
        body = abs(close - open_)
        rng = high - low

        bullish_reject = bearish_reject = strong_body = inside_bar = 0.0

        if rng > 0:
            if (min(open_, close) - low) / rng > 0.5 and body / rng < 0.4:
                bullish_reject = 1.0
            if (high - max(open_, close)) / rng > 0.5 and body / rng < 0.4:
                bearish_reject = 1.0
            if body / rng > 0.65:
                strong_body = 1.0

        if idx > 0:
            prev = self.data.iloc[idx - 1]
            if high < prev["High"] and low > prev["Low"]:
                inside_bar = 1.0

        # ------------------ Support / Resistance ------------------
        dist_support = dist_resistance = near_sr = 0.0
        if row["atr"] > 0:
            if not np.isnan(row["support"]):
                dist_support = (close - row["support"]) / row["atr"]
            if not np.isnan(row["resistance"]):
                dist_resistance = (row["resistance"] - close) / row["atr"]
            if abs(dist_support) < 0.5 or abs(dist_resistance) < 0.5:
                near_sr = 1.0

        # ------------------ Supply / Demand ------------------
        dist_demand = dist_supply = inside_sd = 0.0
        if row["atr"] > 0:
            if not np.isnan(row["demand_low"]):
                dist_demand = (close - row["demand_low"]) / row["atr"]
                if row["demand_low"] <= close <= row["demand_high"]:
                    inside_sd = 1.0

            if not np.isnan(row["supply_high"]):
                dist_supply = (row["supply_high"] - close) / row["atr"]
                if row["supply_low"] <= close <= row["supply_high"]:
                    inside_sd = 1.0

        # ------------------ Regime ------------------
        trend_eff = is_range = 0.0
        if idx >= self.REGIME_WINDOW:
            window = self.data.iloc[idx - self.REGIME_WINDOW:idx]
            net_move = abs(window["Close"].iloc[-1] - window["Close"].iloc[0])
            total_move = window["Close"].diff().abs().sum()
            if total_move > 0:
                trend_eff = net_move / total_move

            price_range = window["High"].max() - window["Low"].min()
            if row["atr"] > 0 and price_range / row["atr"] < 2.0:
                is_range = 1.0

        # ------------------ Trendlines ------------------
        slope_s = slope_m = slope_l = 0.0
        if idx > 20:
            slope_s = np.polyfit(range(10), self.data["Close"].iloc[idx - 10:idx], 1)[0]
            slope_m = np.polyfit(range(20), self.data["Close"].iloc[idx - 20:idx], 1)[0]
        if idx > 50:
            slope_l = np.polyfit(range(50), self.data["Close"].iloc[idx - 50:idx], 1)[0]

        trendline_dist = trend_respect = trend_break = 0.0
        if row["atr"] > 0:
            trendline_dist = slope_m / row["atr"]
            if abs(trendline_dist) < 0.3:
                trend_respect = 1.0
            if abs(trendline_dist) > 1.0:
                trend_break = 1.0

        trend_alignment = float(
            (slope_s > 0 and slope_m > 0 and slope_l > 0) or
            (slope_s < 0 and slope_m < 0 and slope_l < 0)
        )

        # ------------------ Liquidity Sweeps ------------------
        sweep_high = sweep_low = sweep_strength = sweep_reject = 0.0
        if idx > 0 and row["atr"] > 0:
            prev = self.data.iloc[idx - 1]
            if high > prev["High"] and close < prev["High"]:
                sweep_high = 1.0
                sweep_strength = (high - prev["High"]) / row["atr"]
                sweep_reject = 1.0
            elif low < prev["Low"] and close > prev["Low"]:
                sweep_low = 1.0
                sweep_strength = (prev["Low"] - low) / row["atr"]
                sweep_reject = 1.0

        # ------------------ Breakout vs Fakeout ------------------
        breakout = breakout_accept = fakeout = retest = 0.0
        if row["atr"] > 0:
            if close > row["range_high"]:
                breakout = 1.0
                if close - row["range_high"] > 0.5 * row["atr"]:
                    breakout_accept = 1.0
                else:
                    fakeout = 1.0
                if abs(close - row["range_high"]) < row["atr"]:
                    retest = 1.0
            elif close < row["range_low"]:
                breakout = 1.0
                if row["range_low"] - close > 0.5 * row["atr"]:
                    breakout_accept = 1.0
                else:
                    fakeout = 1.0
                if abs(close - row["range_low"]) < row["atr"]:
                    retest = 1.0

        # ------------------ Risk Management ------------------
        risk_to_invalidation, reward_to_target = self._calculate_risk_reward(idx, position)

        atr_expansion = 0.0
        if row["atr"] > 0 and not np.isnan(row["atr_prev"]) and row["atr_prev"] > 0:
            atr_expansion = (row["atr"] - row["atr_prev"]) / row["atr_prev"]

        volatility_spike = 0.0
        if idx >= 10 and row["atr"] > 0:
            recent_atr_mean = self.data["atr"].iloc[idx - 10:idx].mean()
            if recent_atr_mean > 0:
                volatility_spike = max(0.0, (row["atr"] - recent_atr_mean) / recent_atr_mean)

        is_open_window = 0.0
        if self.MARKET_OPEN_MIN <= minute <= self.MARKET_OPEN_MIN + self.OPEN_WINDOW_MIN:
            is_open_window = 1.0

        is_close_window = 0.0
        if self.MARKET_CLOSE_MIN - self.CLOSE_WINDOW_MIN <= minute <= self.MARKET_CLOSE_MIN:
            is_close_window = 1.0

        expected_slippage = 0.0
        if row["atr"] > 0:
            base_slippage = 0.1
            vol_multiplier = 1.0 + volatility_spike
            time_multiplier = 1.5 if (is_open_window or is_close_window) else 1.0
            expected_slippage = base_slippage * vol_multiplier * time_multiplier

        expected_spread = 0.0
        if row["atr"] > 0 and close > 0:
            base_spread_bps = 5.0
            vol_factor = 1.0 + (volatility * 100)
            time_factor = 2.0 if (is_open_window or is_close_window) else 1.0
            expected_spread = (base_spread_bps * vol_factor * time_factor) / 10000.0

        # ------------------ Portfolio Risk ------------------
        risk_budget = 0.02
        if self.current_capital[env_id] > 0:
            capital_ratio = (
                    self.current_capital[env_id] /
                    max(self.peak_capital[env_id], self.current_capital[env_id])
            )
            risk_budget = 0.02 * capital_ratio
            if volatility > 0.02:
                risk_budget *= 0.5

        volatility_risk = 0.0
        if row["atr"] > 0 and close > 0:
            vol_risk_raw = (row["atr"] / close) * (1.0 + atr_expansion + volatility_spike)
            volatility_risk = vol_risk_raw

        drawdown_ratio = 0.0
        if self.peak_capital[env_id] > 0 and self.current_capital[env_id] > 0:
            drawdown_ratio = (
                    (self.peak_capital[env_id] - self.current_capital[env_id]) /
                    self.peak_capital[env_id]
            )

        position_scale_hint = 1.0
        scale_factors = []

        if drawdown_ratio > 0.1:
            scale_factors.append(1.0 - drawdown_ratio)
        if volatility_risk > 0.03:
            scale_factors.append(0.5)
        elif volatility_risk > 0.02:
            scale_factors.append(0.75)
        if is_open_window or is_close_window:
            scale_factors.append(0.7)
        if risk_to_invalidation > 0 and reward_to_target > 0:
            rr_ratio = reward_to_target / risk_to_invalidation
            if rr_ratio < 1.5:
                scale_factors.append(0.5)
            elif rr_ratio > 3.0:
                scale_factors.append(1.5)
        if trades_left <= 3:
            scale_factors.append(0.6)

        if scale_factors:
            position_scale_hint = np.prod(scale_factors)
        position_scale_hint = np.clip(position_scale_hint, 0.1, 1.5)

        # ------------------ Trade Quality (46-51) ------------------
        trade_quality = self._calculate_trade_quality_features(env_id, idx)

        # =====================================================
        # FINAL FEATURE VECTOR – 81 DIMENSIONS
        # =====================================================

        # ── Core 52 (unchanged) ────────────────────────────
        features = np.array([
            p_up, entropy,
            trend_strength, volatility,
            position, trades_left / 15.0,
            minute_of_day,
            bullish_reject,
            bearish_reject,
            strong_body,
            inside_bar,
            np.tanh(dist_support),
            np.tanh(dist_resistance),
            near_sr,
            np.tanh(dist_demand),
            np.tanh(dist_supply),
            inside_sd,
            trend_eff,
            is_range,
            np.tanh(slope_s),
            np.tanh(slope_m),
            np.tanh(slope_l),
            np.tanh(trendline_dist),
            trend_respect,
            trend_break,
            trend_alignment,
            sweep_high,
            sweep_low,
            np.tanh(sweep_strength),
            sweep_reject,
            breakout,
            breakout_accept,
            fakeout,
            retest,
            np.tanh(risk_to_invalidation / 2.0),
            np.tanh(reward_to_target / 3.0),
            np.tanh(atr_expansion * 5.0),
            np.tanh(volatility_spike),
            is_open_window,
            is_close_window,
            np.tanh(expected_slippage * 10.0),
            np.tanh(expected_spread * 1000.0),
            np.tanh(risk_budget * 50.0),
            np.tanh(volatility_risk * 50.0),
            drawdown_ratio,
            position_scale_hint,
            np.tanh(trade_quality['unrealized_r_multiple']),
            np.tanh(trade_quality['favorable_excursion'] / 3.0),
            trade_quality['time_in_trade_norm'],
            np.tanh(trade_quality['recent_expectancy']),
            trade_quality['win_rate_ema'],
            trade_quality['edge_strength']
        ], dtype=np.float32)

        # ── Pattern engine (19 features, indices 52-70) ────
        if pattern_feats is not None:
            features = np.concatenate([features, pattern_feats])
        else:
            features = np.concatenate([features, np.zeros(19, dtype=np.float32)])

        # ── Enhanced Markov extras (6 features, indices 71-76) ──
        # p_down, p_up_2step, state_t1, state_t2, state_t3, pattern_conditioned_p_up
        markov_extras = np.array([
            mk.get("markov_p_down",             0.5),
            mk.get("markov_p_up_2step",         0.5),
            mk.get("markov_state_t1",           0.5),
            mk.get("markov_state_t2",           0.5),
            mk.get("markov_state_t3",           0.5),
            mk.get("pattern_conditioned_p_up",  p_up),
        ], dtype=np.float32)
        features = np.concatenate([features, markov_extras])

        # ── Market structure (12 features, indices 77-88) ──
        if self.market_structure is not None:
            ms_feats = self.market_structure.get_features(idx, atr=row["atr"])
        else:
            ms_feats = np.zeros(12, dtype=np.float32)
        features = np.concatenate([features, ms_feats])

        # ------------------ Normalization ------------------
        features[0] = np.clip(features[0], 0.0, 1.0)
        features[1] = features[1] / np.log2(6)
        features[2] = np.tanh(features[2])
        features[3] = np.tanh(features[3] * 10.0)
        features[17] = np.clip(features[17], 0.0, 1.0)

        assert features.shape == (89,), f"Feature length mismatch: {features.shape}"

        return features

