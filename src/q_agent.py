import numpy as np
from collections import defaultdict
from actions import Action

class QAgent:
    def __init__(
        self,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        eps_min=0.05,
        eps_decay=0.995
    ):
        self.q = defaultdict(lambda: np.zeros(len(Action)))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.eps_min = eps_min
        self.eps_decay = eps_decay

    def act(self, state):
        # ε-greedy, ALWAYS return Action
        if np.random.rand() < self.epsilon:
            return np.random.choice(list(Action))
        return Action(np.argmax(self.q[state]))

    def update(self, s, a, r, s_next, done):
        # Handle both Action enum and raw int
        a_idx = a.value if hasattr(a, "value") else int(a)

        best_next = np.max(self.q[s_next])
        target = r + (0 if done else self.gamma * best_next)

        self.q[s][a_idx] += self.alpha * (target - self.q[s][a_idx])

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    def set_eval(self):
        self.epsilon = 0.0