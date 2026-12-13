"""DreamerV3 categorical RSSM adapted to discrete ForexMind actions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from forexmind.dreamer.config import DreamerConfig


def unimix(logits: Tensor, classes: int, amount: float) -> Tensor:
    probs = F.softmax(logits, dim=-1)
    return (1.0 - amount) * probs + amount / classes


def straight_through_sample(probs: Tensor) -> Tensor:
    hard = F.one_hot(torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).squeeze(-1), probs.shape[-1])
    hard = hard.reshape_as(probs).to(probs.dtype)
    return hard + probs - probs.detach()


@dataclass(frozen=True, slots=True)
class RSSMState:
    deterministic: Tensor
    stochastic: Tensor

    @property
    def features(self) -> Tensor:
        return torch.cat((self.deterministic, self.stochastic.flatten(start_dim=-2)), dim=-1)


class CategoricalRSSM(nn.Module):
    """GRU dynamics with grouped categorical stochastic states.

    ``observe`` uses ``action[t-1]`` to infer ``observation[t]``. Thus a batch
    containing ``T+1`` observations and ``T`` actions follows exactly
    ``o_t -> a_t -> r_t -> o_(t+1)``.
    """

    def __init__(self, config: DreamerConfig) -> None:
        super().__init__()
        self.config = config
        c = config.stochastic_classes
        g = config.stochastic_groups
        self.gru = nn.GRUCell(config.stochastic_dim + config.action_dim, config.rssm_hidden_dim)
        self.prior = nn.Sequential(nn.Linear(config.rssm_hidden_dim, config.model_hidden_dim), nn.SiLU(), nn.Linear(config.model_hidden_dim, g * c))
        self.posterior = nn.Sequential(nn.Linear(config.rssm_hidden_dim + config.feature_dim, config.model_hidden_dim), nn.SiLU(), nn.Linear(config.model_hidden_dim, g * c))

    def initial(self, batch_size: int, device: torch.device | str) -> RSSMState:
        h = torch.zeros(batch_size, self.config.rssm_hidden_dim, device=device)
        z = torch.zeros(batch_size, self.config.stochastic_groups, self.config.stochastic_classes, device=device)
        return RSSMState(h, z)

    def _distribution(self, logits: Tensor) -> Tensor:
        return unimix(logits.reshape(*logits.shape[:-1], self.config.stochastic_groups, self.config.stochastic_classes), self.config.stochastic_classes, self.config.unimix)

    def _step(self, previous: RSSMState, action: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if action.ndim == 1:
            action = F.one_hot(action.long(), self.config.action_dim).to(previous.deterministic.dtype)
        h = self.gru(torch.cat((previous.stochastic.flatten(start_dim=-2), action), dim=-1), previous.deterministic)
        prior = self._distribution(self.prior(h))
        return h, prior, prior

    def imagine_step(self, previous: RSSMState, action: Tensor) -> RSSMState:
        h, prior, _ = self._step(previous, action)
        z = straight_through_sample(prior)
        return RSSMState(h, z)

    def observe_step(self, previous: RSSMState, action: Tensor, embedding: Tensor) -> RSSMState:
        """Posterior update for one real observation after ``action``."""
        h = self.gru(
            torch.cat((previous.stochastic.flatten(start_dim=-2), F.one_hot(action.long(), self.config.action_dim).to(embedding.dtype)), dim=-1),
            previous.deterministic,
        )
        posterior = self._distribution(self.posterior(torch.cat((h, embedding), dim=-1)))
        return RSSMState(h, straight_through_sample(posterior))

    def observe(self, embeddings: Tensor, actions: Tensor) -> dict[str, Tensor | RSSMState]:
        if embeddings.ndim != 3 or actions.ndim != 2 or embeddings.shape[1] != actions.shape[1] + 1:
            raise ValueError("observe expects embeddings [B,T+1,E] and actions [B,T]")
        b, length, _ = embeddings.shape
        state = self.initial(b, embeddings.device)
        hs: list[Tensor] = []
        zs: list[Tensor] = []
        priors: list[Tensor] = []
        posteriors: list[Tensor] = []
        for t in range(length):
            if t == 0:
                h = state.deterministic
                prior = self._distribution(self.prior(h))
            else:
                h = self.gru(
                    torch.cat((state.stochastic.flatten(start_dim=-2), F.one_hot(actions[:, t - 1].long(), self.config.action_dim).to(embeddings.dtype)), dim=-1),
                    state.deterministic,
                )
                prior = self._distribution(self.prior(h))
            posterior = self._distribution(self.posterior(torch.cat((h, embeddings[:, t]), dim=-1)))
            z = straight_through_sample(posterior)
            state = RSSMState(h, z)
            hs.append(h)
            zs.append(z)
            priors.append(prior)
            posteriors.append(posterior)
        return {
            "state": RSSMState(torch.stack(hs, 1), torch.stack(zs, 1)),
            "prior": torch.stack(priors, 1),
            "posterior": torch.stack(posteriors, 1),
        }

    def kl_loss(self, posterior: Tensor, prior: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Log probabilities are safe because unimix floors probabilities.
        p = posterior.clamp_min(1e-8)
        q = prior.clamp_min(1e-8)
        dyn = (p.detach() * (p.detach().log() - q.log())).sum(-1)
        rep = (p * (p.log() - q.detach().log())).sum(-1)
        dyn = dyn.sum(-1).mean()
        rep = rep.sum(-1).mean()
        balanced = self.config.kl_balance * dyn + (1.0 - self.config.kl_balance) * rep
        total = torch.clamp(balanced, min=self.config.free_nats)
        return total, dyn, rep
