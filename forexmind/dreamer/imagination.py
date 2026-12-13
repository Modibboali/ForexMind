"""Imagination rollouts and lambda-return calculation."""

from __future__ import annotations

import torch
from torch import Tensor

from forexmind.dreamer.actor import DreamerActor
from forexmind.dreamer.rssm import RSSMState
from forexmind.dreamer.world_model import DreamerWorldModel


def imagine_rollout(
    world_model: DreamerWorldModel,
    actor: DreamerActor,
    start: RSSMState,
    horizon: int,
) -> dict[str, Tensor]:
    """Dream ``horizon`` transitions from detached posterior seeds."""
    state = RSSMState(start.deterministic.detach(), start.stochastic.detach())
    features = [state.features]
    actions: list[Tensor] = []
    log_probs: list[Tensor] = []
    entropies: list[Tensor] = []
    rewards: list[Tensor] = []
    continues: list[Tensor] = []
    for _ in range(horizon):
        action, log_prob, entropy = actor.sample(features[-1])
        next_state, reward, continuation = world_model.imagine_step(state, action)
        state = RSSMState(next_state.deterministic.detach(), next_state.stochastic.detach())
        actions.append(action)
        log_probs.append(log_prob)
        entropies.append(entropy)
        rewards.append(reward.detach())
        continues.append(continuation.detach())
        features.append(state.features)
    return {
        "features": torch.stack(features[1:], dim=1),
        "bootstrap_features": features[-1],
        "actions": torch.stack(actions, dim=1),
        "log_probs": torch.stack(log_probs, dim=1),
        "entropies": torch.stack(entropies, dim=1),
        "rewards": torch.stack(rewards, dim=1),
        "continues": torch.stack(continues, dim=1),
    }


def lambda_returns(rewards: Tensor, continues: Tensor, values: Tensor, discount: float, lambda_: float) -> Tensor:
    """Dreamer lambda returns, with the final value already supplied."""
    if values.shape[1] != rewards.shape[1] + 1:
        raise ValueError("values must contain one bootstrap value after the rollout")
    result = torch.zeros_like(rewards)
    running = values[:, -1]
    for t in range(rewards.shape[1] - 1, -1, -1):
        one_step = rewards[:, t] + discount * continues[:, t] * values[:, t + 1]
        running = one_step + discount * lambda_ * continues[:, t] * (running - values[:, t + 1])
        result[:, t] = running
    return result
