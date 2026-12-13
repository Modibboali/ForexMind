"""Structured ForexMind encoder/decoder used by the Dreamer world model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from forexmind.dreamer.config import DreamerConfig


@dataclass(frozen=True, slots=True)
class ObservationParts:
    """The four causal components of a ForexMind observation."""

    market: Tensor
    account: Tensor
    time: Tensor
    instrument: Tensor


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, out_dim))


class ForexObservationEncoder(nn.Module):
    """Encode market time series and metadata through separate projections.

    The market branch is a 1-D temporal convolution over ``[B, 64, 5]``;
    metadata branches never get reshaped into the market tensor.
    """

    def __init__(self, config: DreamerConfig) -> None:
        super().__init__()
        self.config = config
        self.market = nn.Sequential(
            nn.Conv1d(config.market_features, config.market_hidden_dim, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(config.market_hidden_dim, config.market_hidden_dim, 3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(config.market_hidden_dim, config.market_hidden_dim),
            nn.LayerNorm(config.market_hidden_dim),
            nn.SiLU(),
        )
        self.account = _mlp(config.account_features, config.account_hidden_dim, config.account_hidden_dim)
        self.time = _mlp(config.time_features, config.time_hidden_dim, config.time_hidden_dim)
        self.instrument = nn.Sequential(
            nn.Linear(config.instrument_features, config.instrument_embedding_dim),
            nn.LayerNorm(config.instrument_embedding_dim),
            nn.SiLU(),
        )
        fused = (
            config.market_hidden_dim
            + config.account_hidden_dim
            + config.time_hidden_dim
            + config.instrument_embedding_dim
        )
        self.fusion = nn.Sequential(nn.Linear(fused, config.feature_dim), nn.LayerNorm(config.feature_dim), nn.SiLU())

    def split(self, observation: Tensor) -> ObservationParts:
        if observation.ndim == 2:
            observation = observation.unsqueeze(1)
        if observation.ndim != 3 or observation.shape[-1] != self.config.observation_dim:
            raise ValueError(
                f"expected [B, T, {self.config.observation_dim}], got {tuple(observation.shape)}"
            )
        m_end = self.config.context_length * self.config.market_features
        a_end = m_end + self.config.account_features
        t_end = a_end + self.config.time_features
        market = observation[..., :m_end].reshape(
            *observation.shape[:-1], self.config.context_length, self.config.market_features
        )
        return ObservationParts(market, observation[..., m_end:a_end], observation[..., a_end:t_end], observation[..., t_end:])

    def forward(self, observation: Tensor) -> Tensor:
        parts = self.split(observation)
        b, t = parts.account.shape[:2]
        market = parts.market.reshape(b * t, self.config.context_length, self.config.market_features).transpose(1, 2)
        m = self.market(market).reshape(b, t, -1)
        a = self.account(parts.account.reshape(b * t, -1)).reshape(b, t, -1)
        ti = self.time(parts.time.reshape(b * t, -1)).reshape(b, t, -1)
        ins = self.instrument(parts.instrument.reshape(b * t, -1)).reshape(b, t, -1)
        return self.fusion(torch.cat((m, a, ti, ins), dim=-1))


class ForexObservationDecoder(nn.Module):
    """Reconstruct each observation component with a dedicated head."""

    def __init__(self, config: DreamerConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.model_hidden_dim
        self.base = nn.Sequential(nn.Linear(config.latent_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.market = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, config.context_length * config.market_features))
        self.account = nn.Linear(hidden, config.account_features)
        self.time = nn.Linear(hidden, config.time_features)
        self.instrument = nn.Linear(hidden, config.instrument_features)

    def forward(self, latent: Tensor) -> ObservationParts:
        if latent.ndim < 2 or latent.shape[-1] != self.config.latent_dim:
            raise ValueError(f"expected latent [..., {self.config.latent_dim}], got {tuple(latent.shape)}")
        h = self.base(latent)
        market = self.market(h).reshape(*h.shape[:-1], self.config.context_length, self.config.market_features)
        return ObservationParts(market, self.account(h), self.time(h), self.instrument(h))

    def loss(self, prediction: ObservationParts, target: ObservationParts) -> dict[str, Tensor]:
        return {
            "market_reconstruction": nn.functional.smooth_l1_loss(prediction.market, target.market),
            "account_reconstruction": nn.functional.smooth_l1_loss(prediction.account, target.account),
            "time_reconstruction": nn.functional.smooth_l1_loss(prediction.time, target.time),
            "instrument_reconstruction": nn.functional.mse_loss(prediction.instrument, target.instrument),
        }


def flatten_observation_parts(parts: ObservationParts) -> Tensor:
    """Flatten decoder output in the exact encoder ordering."""
    return torch.cat((parts.market.flatten(start_dim=-2), parts.account, parts.time, parts.instrument), dim=-1)
