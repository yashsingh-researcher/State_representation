import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PPOActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.feature = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )

        self.policy = nn.Linear(256, action_dim)
        self.value = nn.Linear(256, 1)

    def forward(self, x):
        feat = self.feature(x)
        return self.policy(feat), self.value(feat)


class PPOAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=3e-4,
        gamma=0.99,
        lam=0.95,
        clip_eps=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
    ):
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef

        self.net = PPOActorCritic(state_dim, action_dim).to(DEVICE)
        self.opt = optim.Adam(self.net.parameters(), lr=lr)

    def act(self, state, action_mask):
        state_t = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        with torch.no_grad():
            logits, value = self.net(state_t)

            mask = torch.tensor(action_mask, device=DEVICE)
            logits[0, ~mask] = -1e9


            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return (
            action.item(),
            log_prob.item(),
            value.item()
        )

    def compute_gae(self, rewards, values, dones):
        adv = np.zeros_like(rewards)
        gae = 0.0

        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * (1 - dones[t]) * values[t + 1] - values[t]
            gae = delta + self.gamma * self.lam * (1 - dones[t]) * gae
            adv[t] = gae

        returns = adv + values[:-1]
        return adv, returns

    def update(self, batch, epochs=4, batch_size=512):
        states, actions, logps_old, returns, advs = batch

        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        states = torch.tensor(states, dtype=torch.float32, device=DEVICE)
        actions = torch.tensor(actions, dtype=torch.long, device=DEVICE)
        logps_old = torch.tensor(logps_old, dtype=torch.float32, device=DEVICE)
        returns = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
        advs = torch.tensor(advs, dtype=torch.float32, device=DEVICE)

        for _ in range(epochs):
            idx = torch.randperm(len(states))
            for i in range(0, len(states), batch_size):
                j = idx[i:i + batch_size]

                logits, values = self.net(states[j])
                dist = torch.distributions.Categorical(logits=logits)

                logps = dist.log_prob(actions[j])
                ratio = torch.exp(logps - logps_old[j])

                surr1 = ratio * advs[j]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advs[j]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (returns[j] - values.squeeze(1)).pow(2).mean()
                entropy = dist.entropy().mean()

                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
