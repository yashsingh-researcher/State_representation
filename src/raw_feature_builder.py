# raw_feature_builder.py

import numpy as np


class RawFeatureBuilder:

    def __init__(self, data):
        self.data = data

        # match FeatureBuilder interface
        self.state_dim = 10

    # =====================================================
    # Compatibility Functions
    # =====================================================

    def reset_episode_state(self, env_id):
        pass

    def update_capital_state(self, env_id, capital):
        pass

    # =====================================================
    # Feature Extraction
    # =====================================================

    def get_features(
        self,
        env_id,
        idx,
        position,
        trades_left,
        current_capital=None
    ):

        row = self.data.iloc[idx]

        close = float(row["Close"])

        # -------------------------
        # Candle Geometry
        # -------------------------

        oc = row["Open"] / close - 1.0
        hc = row["High"] / close - 1.0
        lc = row["Low"] / close - 1.0

        # -------------------------
        # Raw Returns
        # -------------------------

        if idx >= 1:
            ret_1 = (
                close /
                float(self.data.iloc[idx - 1]["Close"])
            ) - 1.0
        else:
            ret_1 = 0.0

        if idx >= 5:
            ret_5 = (
                close /
                float(self.data.iloc[idx - 5]["Close"])
            ) - 1.0
        else:
            ret_5 = 0.0

        if idx >= 15:
            ret_15 = (
                close /
                float(self.data.iloc[idx - 15]["Close"])
            ) - 1.0
        else:
            ret_15 = 0.0

        # -------------------------
        # Volume
        # -------------------------

        if "Volume" in self.data.columns:

            volume = float(row["Volume"])

            vol_mean = self.data.iloc[
                max(0, idx - 50):idx + 1
            ]["Volume"].mean()

            volume_norm = volume / (vol_mean + 1e-8)

        else:
            volume_norm = 1.0

        # -------------------------
        # Portfolio Context
        # -------------------------

        position_norm = float(position)

        trades_left_norm = (
            float(trades_left) / 15.0
        )

        if current_capital is None:
            capital_norm = 1.0
        else:
            capital_norm = (
                float(current_capital) /
                1_000_000.0
            )

        # -------------------------
        # Final State
        # -------------------------

        state = np.array([
            ret_1,
            ret_5,
            ret_15,

            oc,
            hc,
            lc,

            volume_norm,

            position_norm,
            trades_left_norm,
            capital_norm
        ], dtype=np.float32)

        return state