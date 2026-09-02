from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class Actor(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1), nn.Sigmoid(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class VectorCritic(nn.Module):
    def __init__(self, state_dim: int, reward_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + 1 + reward_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, reward_dim),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor, preference: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((state, action, preference), dim=-1))


@dataclass
class Transition:
    state: np.ndarray
    action: float
    reward: np.ndarray
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.rows: list[Transition] = []
        self.cursor = 0

    def add(self, row: Transition) -> None:
        if len(self.rows) < self.capacity:
            self.rows.append(row)
        else:
            self.rows[self.cursor] = row
        self.cursor = (self.cursor + 1) % self.capacity

    def sample(self, count: int) -> Sequence[Transition]:
        return random.sample(self.rows, count)

    def __len__(self) -> int:
        return len(self.rows)


@dataclass
class AgentConfig:
    state_dim: int = 10
    reward_dim: int = 4
    hidden_dim: int = 128
    actor_lr: float = 1e-3
    critic_lr: float = 1e-4
    gamma: float = 0.99
    tau: float = 0.01
    batch_size: int = 64
    preference_batch_size: int = 8
    replay_capacity: int = 4000
    exploration_std: float = 0.15
    warmup_episodes: int = 25


class EnvelopeDDPG:
    """One-stage envelope MO-DDPG following Algorithm 1 of the paper."""

    def __init__(self, config: AgentConfig, preference: Sequence[float], device: str = "cpu"):
        self.config = config
        self.device = torch.device(device)
        pref = np.asarray(preference, dtype=np.float32)
        if pref.shape != (config.reward_dim,) or (pref < 0).any() or pref.sum() <= 0:
            raise ValueError("preference must be a nonnegative reward_dim vector")
        self.preference = torch.tensor(pref / pref.sum(), device=self.device)
        self.actor = Actor(config.state_dim, config.hidden_dim).to(self.device)
        self.critic = VectorCritic(config.state_dim, config.reward_dim, config.hidden_dim).to(self.device)
        self.target_actor = Actor(config.state_dim, config.hidden_dim).to(self.device)
        self.target_critic = VectorCritic(config.state_dim, config.reward_dim, config.hidden_dim).to(self.device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.replay = ReplayBuffer(config.replay_capacity)
        self.updates = 0

    def act(self, state: np.ndarray, episode: int, explore: bool = True) -> float:
        if explore and episode < self.config.warmup_episodes:
            return random.random()
        tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = float(self.actor(tensor).item())
        if explore:
            action += float(np.random.normal(0.0, self.config.exploration_std))
        return float(np.clip(action, 0.0, 1.0))

    def remember(self, transition: Transition) -> None:
        self.replay.add(transition)

    def _sample_preferences(self, count: int) -> torch.Tensor:
        rows = np.random.dirichlet(np.ones(self.config.reward_dim), size=count).astype(np.float32)
        return torch.as_tensor(rows, device=self.device)

    def update(self, homotopy_lambda: float) -> dict[str, float] | None:
        c = self.config
        if len(self.replay) < c.batch_size:
            return None
        rows = self.replay.sample(c.batch_size)
        state = torch.as_tensor(np.stack([r.state for r in rows]), device=self.device)
        action = torch.as_tensor([[r.action] for r in rows], dtype=torch.float32, device=self.device)
        reward = torch.as_tensor(np.stack([r.reward for r in rows]), device=self.device)
        next_state = torch.as_tensor(np.stack([r.next_state for r in rows]), device=self.device)
        done = torch.as_tensor([[r.done] for r in rows], dtype=torch.float32, device=self.device)
        preferences = self._sample_preferences(c.preference_batch_size)

        # Envelope filter: for each sampled projection direction, select the vector Q
        # produced by the candidate preference with the largest scalar utility.
        with torch.no_grad():
            next_action = self.target_actor(next_state)
            candidates = []
            for candidate_pref in preferences:
                expanded = candidate_pref.expand(c.batch_size, -1)
                candidates.append(self.target_critic(next_state, next_action, expanded))
            candidate_q = torch.stack(candidates, dim=1)  # [B, K, R]
            targets = []
            for projection in preferences:
                scores = torch.einsum("bkr,r->bk", candidate_q, projection)
                best = scores.argmax(dim=1)
                selected = candidate_q[torch.arange(c.batch_size, device=self.device), best]
                targets.append(reward + c.gamma * (1.0 - done) * selected)
            target = torch.stack(targets, dim=1)

        predictions = []
        for preference in preferences:
            predictions.append(self.critic(state, action, preference.expand(c.batch_size, -1)))
        prediction = torch.stack(predictions, dim=1)
        loss_vector = F.mse_loss(prediction, target)
        projections = preferences.unsqueeze(0)
        loss_projection = F.mse_loss((prediction * projections).sum(-1), (target * projections).sum(-1))
        lam = float(np.clip(homotopy_lambda, 0.0, 1.0))
        critic_loss = (1.0 - lam) * loss_vector + lam * loss_projection
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        policy_action = self.actor(state)
        fixed_pref = self.preference.expand(c.batch_size, -1)
        actor_loss = -(self.critic(state, policy_action, fixed_pref) * fixed_pref).sum(-1).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        with torch.no_grad():
            for target_parameter, parameter in zip(self.target_actor.parameters(), self.actor.parameters()):
                target_parameter.lerp_(parameter, c.tau)
            for target_parameter, parameter in zip(self.target_critic.parameters(), self.critic.parameters()):
                target_parameter.lerp_(parameter, c.tau)
        self.updates += 1
        return {
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
        }
