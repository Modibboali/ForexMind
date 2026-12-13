"""Configurable, CPU-sized DreamerV3 configuration for ForexMind."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from forexmind.observation.encoder import EncoderConfig


@dataclass(frozen=True, slots=True)
class DreamerConfig:
    """All dimensions used by Dreamer, with no image-domain assumptions."""

    context_length: int = 64
    market_features: int = 5
    account_features: int = 10
    time_features: int = 14
    instrument_features: int = 7
    action_dim: int = 10
    market_hidden_dim: int = 64
    account_hidden_dim: int = 32
    time_hidden_dim: int = 32
    instrument_embedding_dim: int = 16
    feature_dim: int = 256
    rssm_hidden_dim: int = 256
    stochastic_groups: int = 8
    stochastic_classes: int = 16
    model_hidden_dim: int = 256
    reward_bins: int = 51
    imagination_horizon: int = 15
    batch_size: int = 8
    sequence_length: int = 32
    replay_capacity: int = 10_000
    learning_rate: float = 3e-4
    actor_learning_rate: float = 8e-5
    critic_learning_rate: float = 8e-5
    discount: float = 0.99
    lambda_: float = 0.95
    unimix: float = 0.01
    kl_balance: float = 0.8
    free_nats: float = 1.0
    entropy_scale: float = 3e-4
    grad_clip: float = 100.0
    target_tau: float = 0.02
    device: str = "cpu"
    seed: int = 42

    def __post_init__(self) -> None:
        for name in (
            "context_length", "market_features", "account_features", "time_features",
            "instrument_features", "action_dim", "feature_dim", "rssm_hidden_dim",
            "stochastic_groups", "stochastic_classes", "model_hidden_dim", "reward_bins",
            "imagination_horizon", "batch_size", "sequence_length", "replay_capacity",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.action_dim != 10:
            raise ValueError("ForexMind Dreamer must use exactly 10 discrete actions")
        if self.reward_bins < 3 or self.reward_bins % 2 == 0:
            raise ValueError("reward_bins must be an odd integer >= 3")
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        if not 0.0 <= self.lambda_ <= 1.0:
            raise ValueError("lambda_ must be in [0, 1]")
        if not 0.0 < self.unimix <= 1.0:
            raise ValueError("unimix must be in (0, 1]")
        if not 0.0 <= self.kl_balance <= 1.0:
            raise ValueError("kl_balance must be in [0, 1]")
        if self.free_nats < 0.0:
            raise ValueError("free_nats must be >= 0")

    @property
    def observation_dim(self) -> int:
        return (
            self.context_length * self.market_features
            + self.account_features
            + self.time_features
            + self.instrument_features
        )

    @property
    def stochastic_dim(self) -> int:
        return self.stochastic_groups * self.stochastic_classes

    @property
    def latent_dim(self) -> int:
        return self.rssm_hidden_dim + self.stochastic_dim

    @classmethod
    def from_encoder_config(cls, encoder_config: EncoderConfig | None = None, **overrides: Any) -> "DreamerConfig":
        enc = encoder_config or EncoderConfig()
        values: dict[str, Any] = {
            "context_length": enc.spec.context_length,
            "market_features": enc.spec.n_market_features,
            "account_features": enc.spec.n_account_features,
            "time_features": enc.spec.n_time_features,
            "instrument_features": enc.spec.n_instruments,
        }
        values.update(overrides)
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["latent_dim"] = self.latent_dim
        result["observation_dim"] = self.observation_dim
        return result
