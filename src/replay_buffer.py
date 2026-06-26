import numpy as np
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity=200_000, n_step=3, gamma=0.99):
        self.capacity = capacity
        self.n_step = n_step
        self.gamma = gamma

        self.buffer = []
        self.priorities = []
        self.pos = 0

        # Track max priority for efficiency
        self.max_priority = 1.0

        # rolling queue for n-step return
        self.n_step_queue = deque(maxlen=n_step)

    # -------------------------------------------------
    def push(self, state, action, reward, next_state, done, epoch):
        self.n_step_queue.append((state, action, reward, next_state, done))

        if len(self.n_step_queue) < self.n_step:
            return

        # -------- N-step return --------
        R = 0.0
        for i, (_, _, r, _, _) in enumerate(self.n_step_queue):
            R += (self.gamma ** i) * r

        s0, a0, _, _, _ = self.n_step_queue[0]
        _, _, _, sn, dn = self.n_step_queue[-1]

        transition = (s0, a0, R, sn, dn)

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(self.max_priority)  # Use cached max
        else:
            self.buffer[self.pos] = transition
            self.priorities[self.pos] = self.max_priority  # Use cached max

        self.pos = (self.pos + 1) % self.capacity

    # -------------------------------------------------
    def sample(self, batch_size, alpha=0.6, beta=0.4):
        priorities = np.array(self.priorities, dtype=np.float32)
        probs = priorities ** alpha
        probs /= probs.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)

        samples = [self.buffer[i] for i in indices]

        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max()

        states, actions, rewards, next_states, dones = zip(*samples)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            indices,
            weights.astype(np.float32)
        )

    # -------------------------------------------------
    def update_priorities(self, indices, td_errors):
        """Update priorities based on TD errors"""
        for idx, err in zip(indices, td_errors):
            priority = abs(err) + 1e-6
            self.priorities[idx] = priority
            # Update max priority if needed
            if priority > self.max_priority:
                self.max_priority = priority

    def __len__(self):
        return len(self.buffer)