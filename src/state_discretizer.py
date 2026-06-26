import numpy as np

class StateDiscretizer:
    def __init__(self, bins):
        """
        bins: list[int]
        One entry per feature
        """
        self.bin_counts = bins
        self.bin_edges = self._build_bins()

    def _build_bins(self):
        edges = []

        # 0: markov_p_up → [0, 1]
        edges.append(np.linspace(0, 1, self.bin_counts[0] + 1)[1:-1])

        # 1: markov_entropy → [0, 1]
        edges.append(np.linspace(0, 1, self.bin_counts[1] + 1)[1:-1])

        # 2: trend_strength → [-1, 1]
        edges.append(np.linspace(-1, 1, self.bin_counts[2] + 1)[1:-1])

        # 3: volatility → [0, 1]
        edges.append(np.linspace(0, 1, self.bin_counts[3] + 1)[1:-1])

        # 4: position → {-1, 0, 1}
        edges.append(np.array([-0.5, 0.5]))

        # 5: trades_left → [0, 1]
        edges.append(np.linspace(0, 1, self.bin_counts[5] + 1)[1:-1])

        # 6: minute_of_day → [0, 1]
        edges.append(np.linspace(0, 1, self.bin_counts[6] + 1)[1:-1])

        # 7: market_activity → [0, 2] (can spike intraday)
        edges.append(np.linspace(0, 2, self.bin_counts[7] + 1)[1:-1])

        return edges

    def discretize(self, state):
        key = []

        for i, val in enumerate(state):
            bins = self.bin_edges[i]

            # Safety clipping
            if i == 2:          # trend_strength
                val = np.clip(val, -1, 1)
            elif i in (0, 1, 3, 5, 6, 7):
                val = np.clip(val, 0, 2)

            idx = np.digitize(val, bins)
            key.append(idx)

        return tuple(key)
