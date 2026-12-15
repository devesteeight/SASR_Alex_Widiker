"""Minimal DQN (Mnih et al., 2015): MLP Q-network, replay buffer, target network, Huber loss."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Stores only the ENVIRONMENT reward. SASR's shaped reward is computed at update
    time from the current success/failure counts (paper, Sec. 4.3)."""

    def __init__(self, capacity: int, state_dim: int, rng: np.random.Generator):
        self.capacity, self.rng = capacity, rng
        self.obs = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, state_dim), dtype=np.float32)
        self.act = np.zeros(capacity, dtype=np.int64)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.ptr, self.size = 0, 0

    def add(self, obs, act, rew, next_obs, terminated):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.term[i] = next_obs, float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {"obs": self.obs[idx], "act": self.act[idx], "rew": self.rew[idx],
                "next_obs": self.next_obs[idx], "term": self.term[idx]}


class DQNAgent:
    def __init__(self, state_dim: int, n_actions: int, lr: float = 1e-3, gamma: float = 0.99,
                 hidden: int = 128, double_dqn: bool = False, device: str = "cpu"):
        self.n_actions, self.gamma, self.double_dqn = n_actions, gamma, double_dqn
        self.device = torch.device(device)
        self.q = QNetwork(state_dim, n_actions, hidden).to(self.device)
        self.q_target = QNetwork(state_dim, n_actions, hidden).to(self.device)
        self.sync_target()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)

    def sync_target(self):
        self.q_target.load_state_dict(self.q.state_dict())

    @torch.no_grad()
    def act(self, obs: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
        if rng.random() < epsilon:
            return int(rng.integers(self.n_actions))
        q = self.q(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def update(self, batch: dict, rewards: np.ndarray) -> float:
        """One gradient step. `rewards` = r_E (+ lambda * R_S for SASR)."""
        t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=self.device)
        obs, next_obs = t(batch["obs"]), t(batch["next_obs"])
        act, term, rew = t(batch["act"], torch.int64), t(batch["term"]), t(rewards)

        q_sa = self.q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.double_dqn:
                next_a = self.q(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.q_target(next_obs).gather(1, next_a).squeeze(1)
            else:
                next_q = self.q_target(next_obs).max(dim=1).values
            # Bootstrapping is cut only at true termination (goal reached),
            # NOT at time-limit truncation.
            target = rew + self.gamma * (1.0 - term) * next_q

        loss = F.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        return float(loss.item())
