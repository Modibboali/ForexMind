"""World-model and imagination actor-critic learner for ForexMind Dreamer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from forexmind.dreamer.actor import DreamerActor
from forexmind.dreamer.config import DreamerConfig
from forexmind.dreamer.critic import DreamerCritic
from forexmind.dreamer.imagination import imagine_rollout, lambda_returns
from forexmind.dreamer.replay import DreamerBatch
from forexmind.dreamer.rssm import RSSMState
from forexmind.dreamer.world_model import DreamerWorldModel


class DreamerTrainer:
    """Three-optimizer Dreamer learner with explicit gradient boundaries."""

    def __init__(self, config: DreamerConfig | None = None) -> None:
        self.config = config or DreamerConfig()
        torch.manual_seed(self.config.seed)
        self.device = torch.device(self.config.device)
        self.world_model = DreamerWorldModel(self.config).to(self.device)
        self.actor = DreamerActor(self.config).to(self.device)
        self.critic = DreamerCritic(self.config).to(self.device)
        self.target_critic = DreamerCritic(self.config).to(self.device)
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.world_optimizer = torch.optim.Adam(self.world_model.parameters(), lr=self.config.learning_rate)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_learning_rate)
        self.updates = 0

    def update(self, batch: DreamerBatch | dict[str, Tensor]) -> dict[str, float]:
        tensors = batch.as_torch(self.device) if isinstance(batch, DreamerBatch) else {key: value.to(self.device) for key, value in batch.items()}
        world_loss, metrics, result = self.world_model.loss(
            tensors["observations"], tensors["actions"], tensors["rewards"], tensors["terminated"], tensors.get("valid_steps")
        )
        self.world_optimizer.zero_grad(set_to_none=True)
        world_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.world_model.parameters(), self.config.grad_clip)
        self.world_optimizer.step()

        state = result["state"]
        assert isinstance(state, RSSMState)
        seed = RSSMState(state.deterministic[:, 0].detach(), state.stochastic[:, 0].detach())
        imagined = imagine_rollout(self.world_model, self.actor, seed, self.config.imagination_horizon)
        features = imagined["features"]
        bootstrap = imagined["bootstrap_features"]
        with torch.no_grad():
            target_values = torch.cat((self.target_critic.value(features), self.target_critic.value(bootstrap).unsqueeze(1)), dim=1)
            returns = lambda_returns(imagined["rewards"], imagined["continues"], target_values, self.config.discount, self.config.lambda_)
        current_values = self.critic.value(features)
        critic_loss = self.critic.loss(features, returns.detach())
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.grad_clip)
        self.critic_optimizer.step()

        advantages = (returns - current_values.detach())
        actor_loss = -(imagined["log_probs"] * advantages).mean() - self.config.entropy_scale * imagined["entropies"].mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.grad_clip)
        self.actor_optimizer.step()
        self.critic.update_target(self.target_critic, self.config.target_tau)
        self.updates += 1
        metrics.update({"world_model_loss": float(world_loss.detach()), "actor_loss": float(actor_loss.detach()), "critic_loss": float(critic_loss.detach()), "mean_return": float(returns.mean().detach()), "mean_imagined_action": float(imagined["actions"].float().mean().detach())})
        return metrics

    def state_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "world_model": self.world_model.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "world_optimizer": self.world_optimizer.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "updates": self.updates,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str | Path, *, strict: bool = True) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.world_model.load_state_dict(state["world_model"], strict=strict)
        self.actor.load_state_dict(state["actor"], strict=strict)
        self.critic.load_state_dict(state["critic"], strict=strict)
        self.target_critic.load_state_dict(state["target_critic"], strict=strict)
        if "world_optimizer" in state:
            self.world_optimizer.load_state_dict(state["world_optimizer"])
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.updates = int(state.get("updates", 0))
