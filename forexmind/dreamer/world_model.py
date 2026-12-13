"""ForexMind Dreamer world model and temporally aligned losses."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from forexmind.dreamer.config import DreamerConfig
from forexmind.dreamer.heads import ContinuationHead, TwoHotHead
from forexmind.dreamer.networks import ForexObservationDecoder, ForexObservationEncoder
from forexmind.dreamer.rssm import CategoricalRSSM, RSSMState


class DreamerWorldModel(nn.Module):
    """Observation encoder + categorical RSSM + component decoders/heads."""

    def __init__(self, config: DreamerConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = ForexObservationEncoder(config)
        self.rssm = CategoricalRSSM(config)
        self.decoder = ForexObservationDecoder(config)
        self.reward = TwoHotHead(config.latent_dim, config.model_hidden_dim, config.reward_bins)
        self.continuation = ContinuationHead(config.latent_dim, config.model_hidden_dim)

    def observe(self, observations: Tensor, actions: Tensor) -> dict[str, Any]:
        embeddings = self.encoder(observations)
        result = self.rssm.observe(embeddings, actions)
        state = result["state"]
        assert isinstance(state, RSSMState)
        return {**result, "embeddings": embeddings, "features": state.features}

    def loss(
        self,
        observations: Tensor,
        actions: Tensor,
        rewards: Tensor,
        terminated: Tensor,
        valid_steps: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, float], dict[str, Any]]:
        result = self.observe(observations, actions)
        features = result["features"]
        assert isinstance(features, Tensor)
        target = self.encoder.split(observations)
        reconstruction = self.decoder(features)
        recon_losses = self.decoder.loss(reconstruction, target)
        prior = result["prior"]
        posterior = result["posterior"]
        assert isinstance(prior, Tensor) and isinstance(posterior, Tensor)
        kl, kl_dyn, kl_rep = self.rssm.kl_loss(posterior[:, 1:], prior[:, 1:])

        # Action t produces reward t and observation t+1. The heads therefore
        # consume the posterior state at t+1, never state t.
        transition_features = features[:, 1:]
        reward_logits = self.reward(transition_features)
        continue_logits = self.continuation(transition_features)
        reward_loss = self.reward.loss(reward_logits, rewards)
        continuation_target = 1.0 - terminated.float()
        continuation_loss = nn.functional.binary_cross_entropy_with_logits(continue_logits, continuation_target)
        if valid_steps is not None:
            mask = valid_steps.float()
            reward_loss = self.reward.loss(reward_logits[mask.bool()], rewards[mask.bool()]) if mask.any() else reward_logits.sum() * 0.0
            continuation_loss = (
                nn.functional.binary_cross_entropy_with_logits(continue_logits[mask.bool()], continuation_target[mask.bool()])
                if mask.any() else continue_logits.sum() * 0.0
            )
        total = sum(recon_losses.values()) + reward_loss + continuation_loss + kl
        metrics = {key: float(value.detach()) for key, value in recon_losses.items()}
        metrics.update({"reward_loss": float(reward_loss.detach()), "continuation_loss": float(continuation_loss.detach()), "kl": float(kl.detach()), "kl_dyn": float(kl_dyn.detach()), "kl_rep": float(kl_rep.detach())})
        result.update({"reward_logits": reward_logits, "continuation_logits": continue_logits})
        return total, metrics, result

    @torch.no_grad()
    def imagine_step(self, state: RSSMState, action: Tensor) -> tuple[RSSMState, Tensor, Tensor]:
        next_state = self.rssm.imagine_step(state, action)
        features = next_state.features
        reward = self.reward.decode(self.reward(features))
        continuation = self.continuation(features).sigmoid()
        return next_state, reward, continuation
