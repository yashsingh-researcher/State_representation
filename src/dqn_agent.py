import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================
# DUELING DQN NETWORK (Better Architecture)
# =====================================================
class DuelingDQN(nn.Module):
    """
    WIDER & DEEPER Dueling architecture for 52 input features
    Rule of thumb: First layer should be 4-8x input dimension
    """

    def __init__(self, input_dim, output_dim):
        super().__init__()

        # MUCH WIDER feature extractor (52 -> 512 -> 512 -> 256)
        self.feature = nn.Sequential(
            nn.Linear(input_dim, 512),  # 52 -> 512 (10x input!)
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 512),  # Wide hidden layer
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(512, 256),  # Compress to 256
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # Value stream: V(s) - "How good is this state?"
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Advantage stream: A(s,a) - "How much better is action a?"
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        features = self.feature(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        # Subtracting mean makes advantages relative
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


# =====================================================
# OPTIMIZED DQN AGENT
# =====================================================
class DQNAgent:
    def __init__(
            self,
            state_dim,
            action_dim,
            lr=3e-4,  # Higher learning rate (was 3e-4)
            gamma=0.99,
            cql_alpha=0.05  # Keep light CQL
    ):
        self.gamma = gamma
        self.cql_alpha = cql_alpha
        self.action_dim = action_dim

        # Use Dueling DQN architecture
        self.policy_net = DuelingDQN(state_dim, action_dim).to(DEVICE)
        self.target_net = DuelingDQN(state_dim, action_dim).to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Adam optimizer with higher LR
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        # Huber loss (more robust than MSE)
        self.loss_fn = nn.SmoothL1Loss(reduction='none')

    def act(self, state, action_mask, epsilon):
        if np.random.rand() < epsilon:
            valid = np.where(action_mask)[0]
            return np.random.choice(valid)

        state_t = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        self.policy_net.eval()
        with torch.no_grad():
            q = self.policy_net(state_t).squeeze(0)
        self.policy_net.train()

        q[~torch.tensor(action_mask, device=DEVICE)] = -1e9
        return q.argmax().item()

    def update(self, batch, weights=None):
        states, actions, rewards, next_states, dones = batch

        states = torch.tensor(states, device=DEVICE, dtype=torch.float32)
        actions = torch.tensor(actions, device=DEVICE, dtype=torch.long)
        rewards = torch.tensor(rewards, device=DEVICE, dtype=torch.float32)
        next_states = torch.tensor(next_states, device=DEVICE, dtype=torch.float32)
        dones = torch.tensor(dones, device=DEVICE, dtype=torch.float32)

        if weights is None:
            weights = torch.ones(len(states), device=DEVICE)
        else:
            weights = torch.tensor(weights, device=DEVICE, dtype=torch.float32)

        # ---------------------------
        # Q(s,a)
        # ---------------------------
        q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ---------------------------
        # Double DQN target
        # ---------------------------
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(1)
            next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = rewards + self.gamma * (1 - dones) * next_q
            target = torch.clamp(target, -10, 10)

        # ---------------------------
        # TD error
        # ---------------------------
        td_errors = target - q

        # ---------------------------
        # PER-weighted Huber loss
        # ---------------------------
        loss = (weights * torch.nn.functional.smooth_l1_loss(q, target, reduction="none")).mean()

        # ---------------------------
        # Conservative Q-Learning
        # ---------------------------
        if self.cql_alpha > 0:
            q_all = self.policy_net(states)
            cql_loss = torch.logsumexp(q_all, dim=1).mean() - q.mean()
            loss = loss + self.cql_alpha * cql_loss

        # ---------------------------
        # Backprop
        # ---------------------------
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        return {
            "loss": loss.item(),
            "q_mean": q.mean().item(),
            "td_errors": td_errors.detach().abs().cpu().numpy()
        }

    def sync_target(self, tau=0.005):
        """
        Soft update: target = tau*policy + (1-tau)*target
        Much more stable than hard updates every N steps
        """
        for target_param, policy_param in zip(
                self.target_net.parameters(),
                self.policy_net.parameters()
        ):
            target_param.data.copy_(
                tau * policy_param.data + (1.0 - tau) * target_param.data
            )