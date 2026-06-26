import numpy as np
from collections import deque


# =====================================================
# ENHANCED MARKOV FEATURE ENGINE
# Replaces markov_features.py
#
# Improvements over original:
#   1. DOJI added as a 7th candle state (was silently dropped)
#   2. Outputs last 3 Markov state IDs (sequence memory)
#   3. Pattern-conditioned p_up: adjusts base p_up using
#      pattern engine signals
#   4. 2-step lookahead probability (via matrix multiplication)
#   5. State entropy normalised to [0, 1]
#
# Outputs 8 features:
#   0  markov_p_up               (prob next candle is UP)
#   1  markov_p_down             (prob next candle is DOWN)
#   2  markov_entropy            (uncertainty, normalised)
#   3  markov_p_up_2step         (2-bar ahead UP probability)
#   4  markov_state_t1           (state id at t-1, normalised)
#   5  markov_state_t2           (state id at t-2, normalised)
#   6  markov_state_t3           (state id at t-3, normalised)
#   7  pattern_conditioned_p_up  (p_up adjusted by pattern signals)
# =====================================================


def get_markov_state(row):
    """
    Classify a single candle row into one of 7 Markov states.
    Adds DOJI as an explicit state instead of dropping it.

    States:
        UP_SMALL, UP_MEDIUM, UP_LARGE
        DOWN_SMALL, DOWN_MEDIUM, DOWN_LARGE
        DOJI
    """
    body = row["Close"] - row["Open"]
    rng  = row["High"] - row["Low"]

    if rng == 0:
        return "DOJI"

    body_ratio = abs(body) / rng

    # Doji: body is tiny relative to range
    if body_ratio < 0.08:
        return "DOJI"

    direction = "UP" if body > 0 else "DOWN"

    if body_ratio < 0.25:
        size = "SMALL"
    elif body_ratio < 0.6:
        size = "MEDIUM"
    else:
        size = "LARGE"

    return f"{direction}_{size}"


def build_transition_matrix(df):
    """
    Build the 7-state transition matrix from a DataFrame.
    Uses Laplace smoothing to avoid zero probabilities.

    Args:
        df: DataFrame with OHLC columns

    Returns:
        P            : np.array (n_states, n_states) — transition matrix
        state_to_id  : dict mapping state name → integer id
        id_to_state  : dict mapping integer id → state name
    """
    df = df.copy()
    df["markov_state"] = df.apply(get_markov_state, axis=1)

    states      = sorted(df["markov_state"].unique())
    state_to_id = {s: i for i, s in enumerate(states)}
    id_to_state = {i: s for s, i in state_to_id.items()}

    df["state_id"] = df["markov_state"].map(state_to_id)

    n      = len(state_to_id)
    counts = np.zeros((n, n))
    ids    = df["state_id"].values

    for i in range(len(ids) - 1):
        counts[ids[i], ids[i + 1]] += 1

    # Laplace smoothing
    P = (counts + 1) / (counts.sum(axis=1, keepdims=True) + n)

    return P, state_to_id, id_to_state


class EnhancedMarkovEngine:
    """
    Drop-in replacement for MarkovFeatureEngine.
    Accepts the same constructor signature but outputs 8 richer features.

    State sequence is maintained per-environment via env_id,
    matching the vectorized environment design.
    """

    def __init__(self, P, state_to_id, max_envs=64):
        self.P          = P
        self.state_to_id = state_to_id
        self.n_states   = len(state_to_id)

        # Precompute UP / DOWN / DOJI state index sets
        self.up_states   = [i for s, i in state_to_id.items() if s.startswith("UP")]
        self.down_states = [i for s, i in state_to_id.items() if s.startswith("DOWN")]
        self.doji_states = [i for s, i in state_to_id.items() if s == "DOJI"]

        # 2-step transition matrix: P² gives 2-bar ahead probabilities
        self.P2 = P @ P

        # Normalisation constant for entropy
        self.max_entropy = np.log(self.n_states)

        # Per-environment state history (last 3 states)
        self.max_envs = max_envs
        # -1 = no state yet
        self.history = np.full((max_envs, 3), -1, dtype=np.int32)

    # --------------------------------------------------
    # Episode management (mirrors FeatureBuilder API)
    # --------------------------------------------------

    def reset_env(self, env_id):
        """Call at start of each episode for this environment."""
        self.history[env_id] = -1

    def reset_all(self):
        """Reset all environments."""
        self.history.fill(-1)

    # --------------------------------------------------
    # Feature extraction
    # --------------------------------------------------

    def get_features(self, state_name, env_id=0, pattern_signals=None):
        """
        Args:
            state_name      : current Markov state string e.g. 'UP_LARGE'
            env_id          : which parallel environment (for history tracking)
            pattern_signals : optional dict or array from PatternEngine.
                              If provided, used to adjust p_up.
                              Expected keys / indices:
                                'engulf_bull' (idx 1), 'engulf_bear' (idx 2),
                                'morning_star' (idx 7), 'evening_star' (idx 8),
                                'three_soldiers' (idx 9), 'three_crows' (idx 10),
                                'v_bottom' (idx 13), 'v_top' (idx 14)

        Returns:
            dict with 8 float features
        """
        # Handle unknown state gracefully (e.g. during warmup)
        if state_name not in self.state_to_id:
            self._push_history(env_id, -1)
            return self._zero_features(env_id)

        sid   = self.state_to_id[state_name]
        probs = self.P[sid]

        # ── Base probabilities ──────────────────────────────
        p_up   = float(probs[self.up_states].sum())
        p_down = float(probs[self.down_states].sum())

        # ── Entropy (normalised to [0, 1]) ──────────────────
        raw_entropy = -np.sum(probs * np.log(probs + 1e-12))
        entropy     = float(np.clip(raw_entropy / (self.max_entropy + 1e-8), 0.0, 1.0))

        # ── 2-step lookahead ────────────────────────────────
        probs2    = self.P2[sid]
        p_up_2   = float(probs2[self.up_states].sum())

        # ── State sequence (history) ─────────────────────────
        h = self.history[env_id]   # shape (3,) — t-1, t-2, t-3
        state_t1 = float(h[0] / self.n_states) if h[0] >= 0 else 0.5
        state_t2 = float(h[1] / self.n_states) if h[1] >= 0 else 0.5
        state_t3 = float(h[2] / self.n_states) if h[2] >= 0 else 0.5

        # ── Pattern-conditioned p_up ─────────────────────────
        pattern_p_up = self._pattern_conditioned_p_up(p_up, pattern_signals)

        # ── Update history ───────────────────────────────────
        self._push_history(env_id, sid)

        return {
            "markov_p_up"              : p_up,
            "markov_p_down"            : p_down,
            "markov_entropy"           : entropy,
            "markov_p_up_2step"        : p_up_2,
            "markov_state_t1"          : state_t1,
            "markov_state_t2"          : state_t2,
            "markov_state_t3"          : state_t3,
            "pattern_conditioned_p_up" : pattern_p_up,
        }

    # --------------------------------------------------
    # Internal helpers
    # --------------------------------------------------

    def _push_history(self, env_id, state_id):
        """Shift history left and insert new state at position 0 (most recent)."""
        self.history[env_id, 2] = self.history[env_id, 1]
        self.history[env_id, 1] = self.history[env_id, 0]
        self.history[env_id, 0] = state_id

    def _zero_features(self, env_id):
        h = self.history[env_id]
        return {
            "markov_p_up"              : 0.5,
            "markov_p_down"            : 0.5,
            "markov_entropy"           : 1.0,
            "markov_p_up_2step"        : 0.5,
            "markov_state_t1"          : float(h[0] / self.n_states) if h[0] >= 0 else 0.5,
            "markov_state_t2"          : float(h[1] / self.n_states) if h[1] >= 0 else 0.5,
            "markov_state_t3"          : float(h[2] / self.n_states) if h[2] >= 0 else 0.5,
            "pattern_conditioned_p_up" : 0.5,
        }

    def _pattern_conditioned_p_up(self, base_p_up, pattern_signals):
        """
        Adjust base p_up using pattern engine signals.

        Bullish patterns push p_up toward 1.0.
        Bearish patterns push p_up toward 0.0.
        Strength of adjustment scales with pattern confidence.

        Max adjustment: ±0.20 (keeps result meaningful, not saturated).
        """
        if pattern_signals is None:
            return base_p_up

        # Pattern signals can be a dict or np.array (PatternEngine output)
        if isinstance(pattern_signals, np.ndarray):
            # Index map from PatternEngine.get_features():
            bull = (pattern_signals[1]   # engulf_bull
                    + pattern_signals[3]  # harami_bull
                    + pattern_signals[5]  # tweezer_bottom
                    + pattern_signals[7]  # morning_star
                    + pattern_signals[9]  # three_soldiers
                    + pattern_signals[11] # three_inside_up
                    + pattern_signals[13] # v_bottom
                    )
            bear = (pattern_signals[2]   # engulf_bear
                    + pattern_signals[4]  # harami_bear
                    + pattern_signals[6]  # tweezer_top
                    + pattern_signals[8]  # evening_star
                    + pattern_signals[10] # three_crows
                    + pattern_signals[12] # three_inside_down
                    + pattern_signals[14] # v_top
                    )
        else:
            bull = (pattern_signals.get("engulf_bull", 0)
                    + pattern_signals.get("harami_bull", 0)
                    + pattern_signals.get("tweezer_bottom", 0)
                    + pattern_signals.get("morning_star", 0)
                    + pattern_signals.get("three_soldiers", 0)
                    + pattern_signals.get("three_inside_up", 0)
                    + pattern_signals.get("v_bottom", 0)
                    )
            bear = (pattern_signals.get("engulf_bear", 0)
                    + pattern_signals.get("harami_bear", 0)
                    + pattern_signals.get("tweezer_top", 0)
                    + pattern_signals.get("evening_star", 0)
                    + pattern_signals.get("three_crows", 0)
                    + pattern_signals.get("three_inside_down", 0)
                    + pattern_signals.get("v_top", 0)
                    )

        # Net signal normalised to [-1, +1]
        net = (bull - bear) / (bull + bear + 1e-6)

        # Adjust p_up by up to ±0.20
        adjusted = base_p_up + 0.20 * net
        return float(np.clip(adjusted, 0.0, 1.0))