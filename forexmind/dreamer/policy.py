"""Environment-facing Dreamer policy state."""

from __future__ import annotations

import numpy as np
import torch

from forexmind.dreamer.actor import DreamerActor
from forexmind.dreamer.rssm import RSSMState, straight_through_sample
from forexmind.dreamer.world_model import DreamerWorldModel


class DreamerAgent:
    """Roll a trained Dreamer model through real observations."""

    def __init__(self, world_model: DreamerWorldModel, actor: DreamerActor, *, deterministic: bool = False) -> None:
        self.name = "DreamerV3"
        self.config = getattr(actor, "config", None)
        self.last_action_index: int | None = None
        self.world_model = world_model
        self.actor = actor
        self.device = next(actor.parameters()).device
        self.deterministic = deterministic
        self.state: RSSMState | None = None
        self.previous_action: torch.Tensor | None = None

    def reset(self, _seed: int | None = None) -> None:
        self.state = None
        self.previous_action = None
        self.last_action_index = None

    @torch.no_grad()
    def act(self, observation: np.ndarray | object, deterministic: bool | None = None) -> int:
        if hasattr(observation, "encoded"):
            observation = getattr(observation, "encoded")
        obs = torch.as_tensor(observation, dtype=torch.float32, device=self.device).reshape(1, 1, -1)
        embedding = self.world_model.encoder(obs)[:, 0]
        if self.state is None:
            self.state = self.world_model.rssm.initial(1, self.device)
            h = self.state.deterministic
            posterior = self.world_model.rssm._distribution(self.world_model.rssm.posterior(torch.cat((h, embedding), dim=-1)))
            self.state = RSSMState(h, straight_through_sample(posterior))
        else:
            assert self.previous_action is not None
            self.state = self.world_model.rssm.observe_step(self.state, self.previous_action, embedding)
        action, _log_prob, _entropy = self.actor.sample(self.state.features, deterministic=self.deterministic if deterministic is None else deterministic)
        self.previous_action = action
        self.last_action_index = int(action.item())
        return self.last_action_index
