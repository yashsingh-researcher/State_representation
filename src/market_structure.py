import numpy as np
import pandas as pd


class MarketStructureEngine:
    """
    Computes market structure features missing from the original FeatureBuilder:

        1. VWAP + distance to VWAP          (2 features)
        2. Daily Pivot Points (P,R1,R2,S1,S2) distances   (5 features)
        3. Fibonacci retracement levels      (3 features)
        4. Dynamic swing trendlines          (2 features)

    Total: 12 features

    Feature index map (output of get_features):
        0   dist_vwap           distance from close to VWAP in ATR units
        1   price_above_vwap    1.0 if close > VWAP, else 0.0
        2   dist_pivot          distance from close to daily pivot P
        3   dist_r1             distance from close to R1
        4   dist_s1             distance from close to S1
        5   near_pivot_level    1.0 if within 0.3 ATR of any pivot level
        6   pivot_breakout      1.0 if close broke above R1 or below S1
        7   fib_zone            which fib zone price is in (0=below, 0.25/0.38/0.5/0.618/1.0=levels)
        8   dist_nearest_fib    distance to nearest fib level in ATR units
        9   fib_confluence      1.0 if near both a fib level AND a pivot level
        10  swing_trendline_dist  distance from close to dynamic swing trendline
        11  trendline_touch      1.0 if price is touching/testing the swing trendline

    Usage:
        engine = MarketStructureEngine(data)
        features = engine.get_features(idx, atr)   # → np.array shape (12,)
    """

    FIB_LEVELS = np.array([0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0])
    PIVOT_WINDOW = 375  # ~1 trading day in minutes for Indian market
    SWING_LOOKBACK = 30  # bars to look back for swing highs/lows
    NEAR_THRESHOLD = 0.3  # ATR units to consider "near" a level

    def __init__(self, data):
        """
        Args:
            data: DataFrame with columns Open, High, Low, Close, Volume (optional), atr, Date, Time
        """
        self.data = data.reset_index(drop=True)
        self.has_volume = "Volume" in data.columns

        self._precompute_vwap()
        self._precompute_daily_pivots()

    # ==========================================================
    # PRECOMPUTATION
    # ==========================================================

    def _precompute_vwap(self):
        """
        Compute intraday VWAP (resets each day).
        VWAP = cumulative(typical_price * volume) / cumulative(volume)
        Falls back to rolling mean of typical price if no volume column.
        """
        df = self.data

        typical = (df["High"] + df["Low"] + df["Close"]) / 3.0

        if self.has_volume:
            df["_tp"] = typical
            df["_tpv"] = typical * df["Volume"]

            # Group by date, compute cumulative sums within each day
            df["_cum_tpv"] = df.groupby("Date")["_tpv"].cumsum()
            df["_cum_vol"] = df.groupby("Date")["Volume"].cumsum()

            self.data["vwap"] = df["_cum_tpv"] / (df["_cum_vol"] + 1e-8)

            # Cleanup temp cols
            df.drop(columns=["_tp", "_tpv", "_cum_tpv", "_cum_vol"], inplace=True)
        else:
            # No volume: use rolling mean of typical price within day as proxy
            self.data["vwap"] = (
                df.groupby("Date")[["High", "Low", "Close"]]
                .transform(lambda x: x.expanding().mean())
                .mean(axis=1)
            )

    def _precompute_daily_pivots(self):
        """
        Classic floor pivot points calculated from PREVIOUS day's OHLC.
        P  = (H + L + C) / 3
        R1 = 2P - L
        R2 = P + (H - L)
        S1 = 2P - H
        S2 = P - (H - L)

        Each row gets the pivot levels from yesterday.
        """
        # Get daily OHLC
        daily = (
            self.data.groupby("Date")
            .agg(daily_high=("High", "max"),
                 daily_low=("Low", "min"),
                 daily_close=("Close", "last"))
            .reset_index()
        )

        daily["pivot"] = (daily["daily_high"] + daily["daily_low"] + daily["daily_close"]) / 3.0
        daily["r1"] = 2 * daily["pivot"] - daily["daily_low"]
        daily["r2"] = daily["pivot"] + (daily["daily_high"] - daily["daily_low"])
        daily["s1"] = 2 * daily["pivot"] - daily["daily_high"]
        daily["s2"] = daily["pivot"] - (daily["daily_high"] - daily["daily_low"])

        # Shift by 1 day — today's pivots come from yesterday's OHLC
        daily_shifted = daily[["Date", "pivot", "r1", "r2", "s1", "s2"]].copy()
        daily_shifted["Date"] = daily_shifted["Date"].shift(-1)
        daily_shifted = daily_shifted.dropna(subset=["Date"])

        self.data = self.data.merge(
            daily_shifted, on="Date", how="left"
        )

    # ==========================================================
    # PUBLIC API
    # ==========================================================

    def get_features(self, idx, atr=None):
        """
        Returns np.array of shape (12,) with market structure features.

        Args:
            idx : integer index into self.data
            atr : current ATR value (float). If None, uses row["atr"].
        """
        if idx < 1:
            return np.zeros(12, dtype=np.float32)

        row = self.data.iloc[idx]
        close = row["Close"]

        if atr is None or np.isnan(atr) or atr <= 0:
            atr = row.get("atr", 0)
            if np.isnan(atr) or atr <= 0:
                return np.zeros(12, dtype=np.float32)

        # ── 1. VWAP ────────────────────────────────────────────
        dist_vwap = 0.0
        price_above_vwap = 0.0

        vwap = row.get("vwap", np.nan)
        if not np.isnan(vwap) and vwap > 0:
            dist_vwap = (close - vwap) / atr
            price_above_vwap = 1.0 if close > vwap else 0.0

        # ── 2. Daily Pivot Points ───────────────────────────────
        pivot = row.get("pivot", np.nan)
        r1 = row.get("r1", np.nan)
        r2 = row.get("r2", np.nan)
        s1 = row.get("s1", np.nan)
        s2 = row.get("s2", np.nan)

        dist_pivot = dist_r1 = dist_s1 = 0.0
        near_pivot_level = 0.0
        pivot_breakout = 0.0

        pivot_levels = []

        if not np.isnan(pivot):
            dist_pivot = (close - pivot) / atr
            pivot_levels.append(pivot)

        if not np.isnan(r1):
            dist_r1 = (close - r1) / atr
            pivot_levels.append(r1)

        if not np.isnan(r2):
            pivot_levels.append(r2)

        if not np.isnan(s1):
            dist_s1 = (close - s1) / atr
            pivot_levels.append(s1)

        if not np.isnan(s2):
            pivot_levels.append(s2)

        if pivot_levels:
            min_dist = min(abs(close - lv) for lv in pivot_levels)
            near_pivot_level = 1.0 if min_dist < self.NEAR_THRESHOLD * atr else 0.0

        # Pivot breakout: closed beyond R1 or S1
        if not np.isnan(r1) and not np.isnan(s1):
            if close > r1 or close < s1:
                pivot_breakout = 1.0

        # ── 3. Fibonacci Retracements ──────────────────────────
        fib_zone = dist_nearest_fib = fib_confluence = 0.0

        if idx >= self.SWING_LOOKBACK:
            window = self.data.iloc[idx - self.SWING_LOOKBACK: idx]
            swing_high = window["High"].max()
            swing_low = window["Low"].min()
            swing_rng = swing_high - swing_low

            if swing_rng > 0:
                # Position of close within the swing range
                pos = (close - swing_low) / swing_rng  # 0 = at low, 1 = at high

                # Which fib zone is price in
                fib_zone = float(pos)  # already [0,1] roughly

                # Distance to nearest fib level
                fib_dists = np.abs(self.FIB_LEVELS - pos) * swing_rng
                nearest_fib_dist = fib_dists.min()
                dist_nearest_fib = nearest_fib_dist / atr

                # Fib confluence: near both a fib level and a pivot level
                near_fib = nearest_fib_dist < self.NEAR_THRESHOLD * atr
                if near_fib and near_pivot_level:
                    fib_confluence = 1.0

        # ── 4. Dynamic Swing Trendlines ─────────────────────────
        swing_trendline_dist = trendline_touch = 0.0

        if idx >= self.SWING_LOOKBACK:
            swing_trendline_dist, trendline_touch = self._swing_trendline(idx, close, atr)

        # ── Assemble ────────────────────────────────────────────
        features = np.array([
            np.tanh(dist_vwap),  # 0  normalised dist to VWAP
            price_above_vwap,  # 1
            np.tanh(dist_pivot),  # 2  normalised dist to pivot P
            np.tanh(dist_r1),  # 3
            np.tanh(dist_s1),  # 4
            near_pivot_level,  # 5
            pivot_breakout,  # 6
            np.clip(fib_zone, 0.0, 1.0),  # 7  position within swing range
            np.tanh(dist_nearest_fib),  # 8  dist to nearest fib level
            fib_confluence,  # 9
            np.tanh(swing_trendline_dist),  # 10
            trendline_touch,  # 11
        ], dtype=np.float32)

        return features

    # ==========================================================
    # DYNAMIC SWING TRENDLINE
    # ==========================================================

    def _swing_trendline(self, idx, close, atr):
        """
        Finds the most recent valid swing trendline by connecting
        the last 2 significant pivot highs or pivot lows within
        SWING_LOOKBACK bars, then measures distance from current
        close to that line.

        Returns:
            dist   : (close - trendline_value) / atr
            touch  : 1.0 if abs(dist) < NEAR_THRESHOLD
        """
        window = self.data.iloc[max(0, idx - self.SWING_LOOKBACK): idx]

        if len(window) < 5:
            return 0.0, 0.0

        highs = window["High"].values
        lows = window["Low"].values
        n = len(highs)

        # Find pivot highs: local maxima (higher than 2 neighbours each side)
        pivot_highs = []
        pivot_lows = []

        for i in range(2, n - 2):
            if highs[i] > highs[i - 1] and highs[i] > highs[i - 2] and \
                    highs[i] > highs[i + 1] and highs[i] > highs[i + 2]:
                pivot_highs.append((i, highs[i]))

            if lows[i] < lows[i - 1] and lows[i] < lows[i - 2] and \
                    lows[i] < lows[i + 1] and lows[i] < lows[i + 2]:
                pivot_lows.append((i, lows[i]))

        best_dist = 0.0
        best_touch = 0.0

        # Try to fit a line through last 2 pivot highs
        if len(pivot_highs) >= 2:
            ph1, ph2 = pivot_highs[-2], pivot_highs[-1]
            slope = (ph2[1] - ph1[1]) / (ph2[0] - ph1[0] + 1e-8)
            # Project line to current bar
            bars_since = n - 1 - ph2[0]
            trendline_val = ph2[1] + slope * bars_since
            dist = (close - trendline_val) / atr
            best_dist = float(dist)
            best_touch = 1.0 if abs(dist) < self.NEAR_THRESHOLD else 0.0

        # Try pivot lows — take whichever is closer to current price
        if len(pivot_lows) >= 2:
            pl1, pl2 = pivot_lows[-2], pivot_lows[-1]
            slope = (pl2[1] - pl1[1]) / (pl2[0] - pl1[0] + 1e-8)
            bars_since = n - 1 - pl2[0]
            trendline_val = pl2[1] + slope * bars_since
            dist = (close - trendline_val) / atr

            if abs(dist) < abs(best_dist):
                best_dist = float(dist)
                best_touch = 1.0 if abs(dist) < self.NEAR_THRESHOLD else 0.0

        return best_dist, best_touch