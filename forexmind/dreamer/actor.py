"""Ten-action categorical Dreamer policy (no action masking)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from forexmind.dreamer.config import DreamerConfig


class DreamerActor(nn.Module):
    def __init__(self, config: DreamerConfig) -> None:
        super().__init__()
        self.action_dim = config.action_dim
        self.net = nn.Sequential(nn.Linear(config.latent_dim, config.model_hidden_dim), nn.SiLU(), nn.Linear(config.model_hidden_dim, self.action_dim))

    def logits(self, features: Tensor) -> Tensor:
        return self.net(features)

    def distribution(self, features: Tensor) -> Categorical:
        return Categorical(logits=self.logits(features))

    def sample(self, features: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        dist = self.distribution(features)
        action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        return action.long(), dist.log_prob(action), dist.entropy()

    def log_prob_entropy(self, features: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        dist = self.distribution(features)
        return dist.log_prob(action.long()), dist.entropy()
