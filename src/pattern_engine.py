import numpy as np


class PatternEngine:
    """
    Detects candlestick and price structure patterns from OHLCV data.

    Outputs 19 confidence scores (all 0.0–1.0) for use as DQN features.

    Pattern groups:
        Single-candle  (4): doji, engulf_bull, engulf_bear, harami, tweezer_bottom, tweezer_top
        Multi-candle   (6): morning_star, evening_star, three_soldiers, three_crows,
                            three_inside_up, three_inside_down
        Structure      (4): v_bottom, v_top, squeeze, hh_ll_score
        Context        (3): short_momentum (3-bar), long_momentum (10-bar),
                            pattern_agreement

    Usage:
        engine = PatternEngine(data)
        features = engine.get_features(idx)   # → np.array shape (19,)
    """

    # Tuning thresholds (all relative to candle range or ATR)
    DOJI_BODY_RATIO     = 0.08   # body < 8% of range → doji
    ENGULF_BODY_RATIO   = 1.05   # current body > 105% of previous body
    STRONG_BODY_RATIO   = 0.60   # body > 60% of range → strong candle
    HAMMER_WICK_RATIO   = 0.55   # lower/upper wick > 55% of range
    TWEEZER_TOLERANCE   = 0.002  # 0.2% price tolerance for tweezer highs/lows
    STAR_GAP_RATIO      = 0.1    # gap > 10% of ATR for star patterns
    SQUEEZE_LOOKBACK    = 20     # bars for consolidation squeeze
    VBOTTOM_LOOKBACK    = 10     # bars for V-bottom / V-top detection
    HH_LL_LOOKBACK      = 20     # bars for higher-highs / lower-lows

    def __init__(self, data):
        """
        Args:
            data: DataFrame with columns Open, High, Low, Close, atr (precomputed)
        """
        self.data = data.reset_index(drop=True)

    # ==========================================================
    # PUBLIC API
    # ==========================================================

    def get_features(self, idx):
        """
        Returns np.array of shape (19,) with all pattern confidence scores.
        All values are clipped to [0.0, 1.0].

        Feature index map:
            0   doji
            1   engulf_bull
            2   engulf_bear
            3   harami_bull
            4   harami_bear
            5   tweezer_bottom
            6   tweezer_top
            7   morning_star
            8   evening_star
            9   three_soldiers
            10  three_crows
            11  three_inside_up
            12  three_inside_down
            13  v_bottom
            14  v_top
            15  squeeze
            16  short_momentum   (3-bar directional score)
            17  long_momentum    (10-bar directional score)
            18  pattern_agreement
        """
        # Need at least 3 candles of history for multi-candle patterns
        if idx < 3:
            return np.zeros(19, dtype=np.float32)

        row   = self.data.iloc[idx]
        prev1 = self.data.iloc[idx - 1]
        prev2 = self.data.iloc[idx - 2]

        atr = row["atr"] if not np.isnan(row["atr"]) and row["atr"] > 0 else None

        # ── Single candle ──────────────────────────────────────
        doji         = self._doji(row)
        engulf_bull  = self._engulf(row, prev1, bullish=True)
        engulf_bear  = self._engulf(row, prev1, bullish=False)
        harami_bull  = self._harami(row, prev1, bullish=True)
        harami_bear  = self._harami(row, prev1, bullish=False)
        twz_bot      = self._tweezer(row, prev1, bottom=True)
        twz_top      = self._tweezer(row, prev1, bottom=False)

        # ── Multi-candle ───────────────────────────────────────
        morning_star      = self._morning_star(row, prev1, prev2, atr)
        evening_star      = self._evening_star(row, prev1, prev2, atr)
        three_soldiers    = self._three_soldiers(row, prev1, prev2)
        three_crows       = self._three_crows(row, prev1, prev2)
        three_inside_up   = self._three_inside_up(row, prev1, prev2)
        three_inside_down = self._three_inside_down(row, prev1, prev2)

        # ── Structure ──────────────────────────────────────────
        v_bottom = self._v_bottom(idx, atr)
        v_top    = self._v_top(idx, atr)
        squeeze  = self._squeeze(idx, atr)

        # ── Context ────────────────────────────────────────────
        short_mom = self._momentum(idx, window=3)
        long_mom  = self._momentum(idx, window=10)

        # Agreement: do bullish patterns outnumber bearish or vice versa?
        bull_signals = engulf_bull + harami_bull + twz_bot + morning_star + three_soldiers + three_inside_up + v_bottom
        bear_signals = engulf_bear + harami_bear + twz_top + evening_star + three_crows + three_inside_down + v_top
        total = bull_signals + bear_signals
        pattern_agreement = abs(bull_signals - bear_signals) / (total + 1e-6)
        pattern_agreement = float(np.clip(pattern_agreement, 0.0, 1.0))

        features = np.array([
            doji,
            engulf_bull,
            engulf_bear,
            harami_bull,
            harami_bear,
            twz_bot,
            twz_top,
            morning_star,
            evening_star,
            three_soldiers,
            three_crows,
            three_inside_up,
            three_inside_down,
            v_bottom,
            v_top,
            squeeze,
            short_mom,
            long_mom,
            pattern_agreement,
        ], dtype=np.float32)

        return np.clip(features, 0.0, 1.0)

    # ==========================================================
    # SINGLE CANDLE PATTERNS
    # ==========================================================

    def _doji(self, row):
        """
        Body is very small relative to range → indecision / potential reversal.
        Confidence scales with how small the body is.
        Includes standard doji, gravestone (upper wick dominant),
        dragonfly (lower wick dominant) and spinning top.
        """
        rng = row["High"] - row["Low"]
        if rng <= 0:
            return 0.0

        body = abs(row["Close"] - row["Open"])
        body_ratio = body / rng

        if body_ratio > self.DOJI_BODY_RATIO * 2:
            return 0.0

        # Scale: perfect doji (body=0) → 1.0, threshold body → 0.0
        confidence = 1.0 - (body_ratio / (self.DOJI_BODY_RATIO * 2))
        return float(np.clip(confidence, 0.0, 1.0))

    def _engulf(self, row, prev, bullish):
        """
        Current candle body completely engulfs previous candle body.
        Bullish: current is green, previous is red, current body > previous body.
        Confidence scales with how much bigger current body is.
        """
        curr_body = row["Close"] - row["Open"]
        prev_body = prev["Close"] - prev["Open"]

        if bullish:
            if curr_body <= 0 or prev_body >= 0:
                return 0.0
            # Current green engulfs previous red
            if row["Open"] > prev["Close"] or row["Close"] < prev["Open"]:
                return 0.0
        else:
            if curr_body >= 0 or prev_body <= 0:
                return 0.0
            # Current red engulfs previous green
            if row["Open"] < prev["Close"] or row["Close"] > prev["Open"]:
                return 0.0

        ratio = abs(curr_body) / (abs(prev_body) + 1e-8)
        confidence = np.clip((ratio - 1.0) / (self.ENGULF_BODY_RATIO * 2), 0.0, 1.0)
        return float(confidence)

    def _harami(self, row, prev, bullish):
        """
        Opposite of engulfing: current body is inside previous body.
        Signals potential reversal / pause.
        """
        curr_body_top    = max(row["Close"], row["Open"])
        curr_body_bottom = min(row["Close"], row["Open"])
        prev_body_top    = max(prev["Close"], prev["Open"])
        prev_body_bottom = min(prev["Close"], prev["Open"])

        # Current body must be inside previous body
        if curr_body_top > prev_body_top or curr_body_bottom < prev_body_bottom:
            return 0.0

        curr_body = row["Close"] - row["Open"]
        prev_body = prev["Close"] - prev["Open"]

        if bullish:
            # Previous red, current green
            if prev_body >= 0 or curr_body <= 0:
                return 0.0
        else:
            # Previous green, current red
            if prev_body <= 0 or curr_body >= 0:
                return 0.0

        # Confidence: smaller current body relative to previous = stronger signal
        ratio = abs(curr_body) / (abs(prev_body) + 1e-8)
        confidence = 1.0 - np.clip(ratio, 0.0, 1.0)
        return float(confidence)

    def _tweezer(self, row, prev, bottom):
        """
        Two candles with nearly identical lows (bottom) or highs (top).
        Signals rejection at a level → reversal likely.
        """
        if bottom:
            diff = abs(row["Low"] - prev["Low"])
            ref  = (row["Low"] + prev["Low"]) / 2 + 1e-8
            # Bullish tweezer: prev red, current green
            if prev["Close"] >= prev["Open"] or row["Close"] <= row["Open"]:
                return 0.0
        else:
            diff = abs(row["High"] - prev["High"])
            ref  = (row["High"] + prev["High"]) / 2 + 1e-8
            # Bearish tweezer: prev green, current red
            if prev["Close"] <= prev["Open"] or row["Close"] >= row["Open"]:
                return 0.0

        tolerance = self.TWEEZER_TOLERANCE * ref
        if diff > tolerance:
            return 0.0

        confidence = 1.0 - (diff / (tolerance + 1e-8))
        return float(np.clip(confidence, 0.0, 1.0))

    # ==========================================================
    # MULTI-CANDLE PATTERNS
    # ==========================================================

    def _morning_star(self, row, prev1, prev2, atr):
        """
        3-candle bullish reversal:
            prev2: strong red candle
            prev1: small body (star) — indecision
            row:   strong green candle closing into prev2's body
        """
        # prev2 must be red and strong
        if prev2["Close"] >= prev2["Open"]:
            return 0.0
        prev2_body = abs(prev2["Close"] - prev2["Open"])
        prev2_rng  = prev2["High"] - prev2["Low"]
        if prev2_rng > 0 and prev2_body / prev2_rng < self.STRONG_BODY_RATIO * 0.7:
            return 0.0

        # prev1 must be small body (the star)
        prev1_body = abs(prev1["Close"] - prev1["Open"])
        prev1_rng  = prev1["High"] - prev1["Low"]
        if prev1_rng > 0 and prev1_body / prev1_rng > 0.4:
            return 0.0

        # row must be green and close above midpoint of prev2
        if row["Close"] <= row["Open"]:
            return 0.0
        midpoint = (prev2["Open"] + prev2["Close"]) / 2
        if row["Close"] < midpoint:
            return 0.0

        # Confidence: how far above midpoint current close is
        penetration = (row["Close"] - midpoint) / (prev2["Open"] - prev2["Close"] + 1e-8)
        confidence = np.clip(penetration, 0.0, 1.0)
        return float(confidence)

    def _evening_star(self, row, prev1, prev2, atr):
        """
        3-candle bearish reversal — mirror of morning star.
            prev2: strong green candle
            prev1: small body (star)
            row:   strong red candle closing into prev2's body
        """
        if prev2["Close"] <= prev2["Open"]:
            return 0.0
        prev2_body = abs(prev2["Close"] - prev2["Open"])
        prev2_rng  = prev2["High"] - prev2["Low"]
        if prev2_rng > 0 and prev2_body / prev2_rng < self.STRONG_BODY_RATIO * 0.7:
            return 0.0

        prev1_body = abs(prev1["Close"] - prev1["Open"])
        prev1_rng  = prev1["High"] - prev1["Low"]
        if prev1_rng > 0 and prev1_body / prev1_rng > 0.4:
            return 0.0

        if row["Close"] >= row["Open"]:
            return 0.0
        midpoint = (prev2["Open"] + prev2["Close"]) / 2
        if row["Close"] > midpoint:
            return 0.0

        penetration = (midpoint - row["Close"]) / (prev2["Close"] - prev2["Open"] + 1e-8)
        confidence = np.clip(penetration, 0.0, 1.0)
        return float(confidence)

    def _three_soldiers(self, row, prev1, prev2):
        """
        Three consecutive strong green candles with higher closes.
        Strong bullish continuation signal.
        """
        candles = [prev2, prev1, row]

        for c in candles:
            if c["Close"] <= c["Open"]:
                return 0.0
            rng = c["High"] - c["Low"]
            body = c["Close"] - c["Open"]
            if rng > 0 and body / rng < self.STRONG_BODY_RATIO * 0.6:
                return 0.0

        # Each close must be higher than previous
        if not (prev2["Close"] < prev1["Close"] < row["Close"]):
            return 0.0

        # Each open should be within the previous candle's body
        if prev1["Open"] < prev2["Open"] or prev1["Open"] > prev2["Close"]:
            return 0.0
        if row["Open"] < prev1["Open"] or row["Open"] > prev1["Close"]:
            return 0.0

        # Confidence: avg body ratio across 3 candles
        avg_body_ratio = np.mean([
            (c["Close"] - c["Open"]) / (c["High"] - c["Low"] + 1e-8)
            for c in candles
        ])
        return float(np.clip(avg_body_ratio, 0.0, 1.0))

    def _three_crows(self, row, prev1, prev2):
        """
        Three consecutive strong red candles with lower closes.
        Strong bearish continuation signal.
        """
        candles = [prev2, prev1, row]

        for c in candles:
            if c["Close"] >= c["Open"]:
                return 0.0
            rng = c["High"] - c["Low"]
            body = abs(c["Close"] - c["Open"])
            if rng > 0 and body / rng < self.STRONG_BODY_RATIO * 0.6:
                return 0.0

        if not (prev2["Close"] > prev1["Close"] > row["Close"]):
            return 0.0

        if prev1["Open"] > prev2["Open"] or prev1["Open"] < prev2["Close"]:
            return 0.0
        if row["Open"] > prev1["Open"] or row["Open"] < prev1["Close"]:
            return 0.0

        avg_body_ratio = np.mean([
            abs(c["Close"] - c["Open"]) / (c["High"] - c["Low"] + 1e-8)
            for c in candles
        ])
        return float(np.clip(avg_body_ratio, 0.0, 1.0))

    def _three_inside_up(self, row, prev1, prev2):
        """
        Bullish confirmation pattern:
            prev2: strong red candle
            prev1: small green candle inside prev2's body (harami)
            row:   green candle closing above prev2's open
        """
        # prev2 strong red
        if prev2["Close"] >= prev2["Open"]:
            return 0.0

        # prev1 green and inside prev2 body
        if prev1["Close"] <= prev1["Open"]:
            return 0.0
        if (min(prev1["Open"], prev1["Close"]) < min(prev2["Open"], prev2["Close"]) or
                max(prev1["Open"], prev1["Close"]) > max(prev2["Open"], prev2["Close"])):
            return 0.0

        # row green and closes above prev2's open
        if row["Close"] <= row["Open"]:
            return 0.0
        if row["Close"] <= prev2["Open"]:
            return 0.0

        penetration = (row["Close"] - prev2["Open"]) / (abs(prev2["Close"] - prev2["Open"]) + 1e-8)
        return float(np.clip(penetration * 0.5, 0.0, 1.0))

    def _three_inside_down(self, row, prev1, prev2):
        """
        Bearish confirmation — mirror of three inside up.
            prev2: strong green candle
            prev1: small red candle inside prev2 body
            row:   red candle closing below prev2's open
        """
        if prev2["Close"] <= prev2["Open"]:
            return 0.0

        if prev1["Close"] >= prev1["Open"]:
            return 0.0
        if (min(prev1["Open"], prev1["Close"]) < min(prev2["Open"], prev2["Close"]) or
                max(prev1["Open"], prev1["Close"]) > max(prev2["Open"], prev2["Close"])):
            return 0.0

        if row["Close"] >= row["Open"]:
            return 0.0
        if row["Close"] >= prev2["Open"]:
            return 0.0

        penetration = (prev2["Open"] - row["Close"]) / (abs(prev2["Close"] - prev2["Open"]) + 1e-8)
        return float(np.clip(penetration * 0.5, 0.0, 1.0))

    # ==========================================================
    # STRUCTURE PATTERNS
    # ==========================================================

    def _v_bottom(self, idx, atr):
        """
        Sharp drop followed by sharp recovery over VBOTTOM_LOOKBACK bars.
        The "spoon" or "V-recovery" pattern.
        Confidence scales with sharpness and symmetry of the V.
        """
        if idx < self.VBOTTOM_LOOKBACK or atr is None:
            return 0.0

        window = self.data.iloc[idx - self.VBOTTOM_LOOKBACK: idx + 1]
        closes = window["Close"].values
        lows   = window["Low"].values

        trough_idx = int(np.argmin(lows))

        # Trough must not be at either end
        if trough_idx == 0 or trough_idx == len(lows) - 1:
            return 0.0

        left_drop    = closes[0] - lows[trough_idx]
        right_recov  = closes[-1] - lows[trough_idx]

        if left_drop <= 0 or right_recov <= 0:
            return 0.0

        # Both legs must be meaningful (> 1 ATR)
        if left_drop < atr or right_recov < atr:
            return 0.0

        # Symmetry score: how balanced the two legs are
        symmetry = min(left_drop, right_recov) / (max(left_drop, right_recov) + 1e-8)

        # Depth score: how deep the trough is relative to ATR
        depth = np.clip(left_drop / (atr * 3), 0.0, 1.0)

        confidence = symmetry * depth
        return float(np.clip(confidence, 0.0, 1.0))

    def _v_top(self, idx, atr):
        """
        Sharp rally followed by sharp drop — inverted V / distribution top.
        """
        if idx < self.VBOTTOM_LOOKBACK or atr is None:
            return 0.0

        window = self.data.iloc[idx - self.VBOTTOM_LOOKBACK: idx + 1]
        closes = window["Close"].values
        highs  = window["High"].values

        peak_idx = int(np.argmax(highs))

        if peak_idx == 0 or peak_idx == len(highs) - 1:
            return 0.0

        left_rally  = highs[peak_idx] - closes[0]
        right_drop  = highs[peak_idx] - closes[-1]

        if left_rally <= 0 or right_drop <= 0:
            return 0.0

        if left_rally < atr or right_drop < atr:
            return 0.0

        symmetry = min(left_rally, right_drop) / (max(left_rally, right_drop) + 1e-8)
        depth    = np.clip(left_rally / (atr * 3), 0.0, 1.0)

        confidence = symmetry * depth
        return float(np.clip(confidence, 0.0, 1.0))

    def _squeeze(self, idx, atr):
        """
        Consolidation squeeze: price range contracting over SQUEEZE_LOOKBACK bars.
        High confidence = tight coil, likely breakout imminent.
        Based on comparing recent range to historical range.
        """
        if idx < self.SQUEEZE_LOOKBACK * 2 or atr is None:
            return 0.0

        recent   = self.data.iloc[idx - self.SQUEEZE_LOOKBACK: idx]
        baseline = self.data.iloc[idx - self.SQUEEZE_LOOKBACK * 2: idx - self.SQUEEZE_LOOKBACK]

        recent_range   = recent["High"].max() - recent["Low"].min()
        baseline_range = baseline["High"].max() - baseline["Low"].min()

        if baseline_range <= 0:
            return 0.0

        compression = 1.0 - (recent_range / (baseline_range + 1e-8))
        return float(np.clip(compression, 0.0, 1.0))

    # ==========================================================
    # CONTEXT / MOMENTUM
    # ==========================================================

    def _momentum(self, idx, window):
        """
        Directional momentum over `window` bars.
        Returns score in [0, 1] where:
            1.0 = all candles green (strong bull momentum)
            0.0 = all candles red (strong bear momentum)
            0.5 = mixed
        """
        if idx < window:
            return 0.5

        candles = self.data.iloc[idx - window: idx]
        green = (candles["Close"] > candles["Open"]).sum()
        score = green / window
        return float(np.clip(score, 0.0, 1.0))