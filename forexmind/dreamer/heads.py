"""DreamerV3 symlog/two-hot scalar heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def symlog(value: Tensor) -> Tensor:
    return torch.sign(value) * torch.log1p(value.abs())


def symexp(value: Tensor) -> Tensor:
    return torch.sign(value) * torch.expm1(value.abs())


def twohot(value: Tensor, bins: Tensor) -> Tensor:
    value = symlog(value).clamp(float(bins[0]), float(bins[-1]))
    index = torch.bucketize(value, bins).clamp(1, len(bins) - 1)
    lower = bins[index - 1]
    upper = bins[index]
    upper_weight = (value - lower) / (upper - lower).clamp_min(1e-6)
    out = torch.zeros(*value.shape, bins.numel(), device=value.device, dtype=value.dtype)
    out.scatter_(-1, (index - 1).unsqueeze(-1), (1.0 - upper_weight).unsqueeze(-1))
    out.scatter_add_(-1, index.unsqueeze(-1), upper_weight.unsqueeze(-1))
    return out


class TwoHotHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, bins: int) -> None:
        super().__init__()
        self.bins = bins
        self.register_buffer("support", torch.linspace(-5.0, 5.0, bins))
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, bins))

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)

    def decode(self, logits: Tensor) -> Tensor:
        probs = logits.softmax(dim=-1)
        return symexp((probs * self.support).sum(dim=-1))

    def loss(self, logits: Tensor, target: Tensor) -> Tensor:
        return -(twohot(target, self.support) * logits.log_softmax(dim=-1)).sum(dim=-1).mean()


class ContinuationHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features).squeeze(-1)
