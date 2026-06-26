from actions import Action

class RuleBasedAgent:
    def act(self, features):
        """
        features = [
            0: markov_p_up
            1: markov_entropy
            2: trend_strength
            3: volatility
            4: position
            5: trades_left
            6: minute_of_day
        ]
        """

        p_up = features[0]
        entropy = features[1]
        trend = features[2]
        vol = features[3]
        position = features[4]
        trades_left = features[5]

        # ---- No trades left ----
        if trades_left <= 0:
            return Action.HOLD

        # ---- Exit logic ----
        if position == 1 and (p_up < 0.48 or entropy > 0.9):
            return Action.EXIT

        if position == -1 and (p_up > 0.52 or entropy > 0.9):
            return Action.EXIT

        # ---- Entry logic ----
        if position == 0:
            if p_up > 0.55 and trend > 0.3 and vol < 0.01:
                return Action.BUY

            if p_up < 0.45 and trend < -0.3 and vol < 0.01:
                return Action.SELL

        return Action.HOLD
