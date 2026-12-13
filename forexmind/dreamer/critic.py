"""Distributional Dreamer critic with an EMA slow target."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from forexmind.dreamer.config import DreamerConfig
from forexmind.dreamer.heads import TwoHotHead


class DreamerCritic(nn.Module):
    def __init__(self, config: DreamerConfig) -> None:
        super().__init__()
        self.head = TwoHotHead(config.latent_dim, config.model_hidden_dim, config.reward_bins)

    def forward(self, features: Tensor) -> Tensor:
        return self.head(features)

    def value(self, features: Tensor) -> Tensor:
        return self.head.decode(self(features))

    def loss(self, features: Tensor, target: Tensor) -> Tensor:
        return self.head.loss(self(features), target)

    @torch.no_grad()
    def update_target(self, target: "DreamerCritic", tau: float) -> None:
        for source, destination in zip(self.parameters(), target.parameters(), strict=True):
            destination.mul_(1.0 - tau).add_(source, alpha=tau)
