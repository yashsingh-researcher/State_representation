import numpy as np


class MarkovFeatureEngine:
    def __init__(self, P, state_to_id):
        self.P = P
        self.state_to_id = state_to_id

        # Precompute UP / DOWN state indices
        self.up_states = [
            i for s, i in state_to_id.items() if s.startswith("UP")
        ]
        self.down_states = [
            i for s, i in state_to_id.items() if s.startswith("DOWN")
        ]

    def get_features(self, state_name):
        """
        Input:
            state_name (str): e.g. 'UP_LARGE'

        Output:
            dict with Markov features
        """

        sid = self.state_to_id[state_name]
        probs = self.P[sid]

        p_up = probs[self.up_states].sum()
        p_down = probs[self.down_states].sum()

        entropy = -np.sum(probs * np.log(probs + 1e-12))

        return {
            "markov_p_up": float(p_up),
            "markov_p_down": float(p_down),
            "markov_entropy": float(entropy)
        }
