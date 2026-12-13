"""Episode replay for Dreamer: contiguous sequences never cross boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class DreamerEpisode:
    """One complete episode with ``T`` transitions and ``T+1`` observations."""

    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    instrument: str = ""

    def validate(self, action_dim: int = 10) -> None:
        obs = np.asarray(self.observations)
        actions = np.asarray(self.actions)
        rewards = np.asarray(self.rewards)
        terminated = np.asarray(self.terminated)
        truncated = np.asarray(self.truncated)
        if obs.ndim != 2 or actions.ndim != 1 or obs.shape[0] != len(actions) + 1:
            raise ValueError("episode requires observations [T+1,D] and actions [T]")
        if any(len(value) != len(actions) for value in (rewards, terminated, truncated)):
            raise ValueError("episode transition arrays must all have length T")
        if len(actions) == 0:
            raise ValueError("episode must contain at least one transition")
        if not np.isfinite(obs).all() or not np.isfinite(rewards).all():
            raise ValueError("episode contains non-finite values")
        if np.any(actions < 0) or np.any(actions >= action_dim):
            raise ValueError("episode action outside [0, action_dim)")
        if np.any(terminated & truncated):
            raise ValueError("a transition cannot be both terminated and truncated")
        if np.any(terminated[:-1]) or np.any(truncated[:-1]):
            raise ValueError("episode boundary must be its final transition")

    def __len__(self) -> int:
        return int(len(self.actions))


@dataclass(frozen=True, slots=True)
class DreamerBatch:
    observations: np.ndarray  # [B, L+1, D]
    actions: np.ndarray  # [B, L]
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    valid_steps: np.ndarray
    instruments: tuple[str, ...]

    def as_torch(self, device: Any = "cpu") -> dict[str, Any]:
        import torch

        return {
            "observations": torch.as_tensor(self.observations, dtype=torch.float32, device=device),
            "actions": torch.as_tensor(self.actions, dtype=torch.long, device=device),
            "rewards": torch.as_tensor(self.rewards, dtype=torch.float32, device=device),
            "terminated": torch.as_tensor(self.terminated, dtype=torch.bool, device=device),
            "truncated": torch.as_tensor(self.truncated, dtype=torch.bool, device=device),
            "valid_steps": torch.as_tensor(self.valid_steps, dtype=torch.bool, device=device),
        }


class EpisodeReplayBuffer:
    """FIFO episode store with fixed-size, padded contiguous sequence sampling."""

    def __init__(self, capacity: int = 10_000, sequence_length: int = 32, seed: int = 0) -> None:
        if capacity <= 0 or sequence_length <= 0:
            raise ValueError("capacity and sequence_length must be > 0")
        self.capacity = capacity
        self.sequence_length = sequence_length
        self._episodes: list[DreamerEpisode] = []
        self._rng = np.random.default_rng(seed)

    @property
    def episodes(self) -> tuple[DreamerEpisode, ...]:
        return tuple(self._episodes)

    @property
    def num_transitions(self) -> int:
        return sum(len(episode) for episode in self._episodes)

    def add(self, episode: DreamerEpisode) -> None:
        episode.validate()
        self._episodes.append(episode)
        if len(self._episodes) > self.capacity:
            del self._episodes[: len(self._episodes) - self.capacity]

    def sample(self, batch_size: int, rng: np.random.Generator | None = None) -> DreamerBatch:
        if not self._episodes:
            raise ValueError("cannot sample an empty replay buffer")
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        generator = rng or self._rng
        observations: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        rewards: list[np.ndarray] = []
        terminated: list[np.ndarray] = []
        truncated: list[np.ndarray] = []
        valid: list[np.ndarray] = []
        instruments: list[str] = []
        for _ in range(batch_size):
            episode = self._episodes[int(generator.integers(len(self._episodes)))]
            start = int(generator.integers(len(episode)))
            count = min(self.sequence_length, len(episode) - start)
            obs = np.repeat(episode.observations[start + count][None], self.sequence_length + 1, axis=0)
            act = np.zeros(self.sequence_length, dtype=np.int64)
            rew = np.zeros(self.sequence_length, dtype=np.float32)
            term = np.zeros(self.sequence_length, dtype=bool)
            trunc = np.zeros(self.sequence_length, dtype=bool)
            mask = np.zeros(self.sequence_length, dtype=bool)
            obs[: count + 1] = episode.observations[start : start + count + 1]
            act[:count] = episode.actions[start : start + count]
            rew[:count] = episode.rewards[start : start + count]
            term[:count] = episode.terminated[start : start + count]
            trunc[:count] = episode.truncated[start : start + count]
            mask[:count] = True
            observations.append(obs)
            actions.append(act)
            rewards.append(rew)
            terminated.append(term)
            truncated.append(trunc)
            valid.append(mask)
            instruments.append(episode.instrument)
        return DreamerBatch(np.stack(observations), np.stack(actions), np.stack(rewards), np.stack(terminated), np.stack(truncated), np.stack(valid), tuple(instruments))

    def state_dict(self) -> dict[str, Any]:
        return {"capacity": self.capacity, "sequence_length": self.sequence_length, "episodes": len(self._episodes), "transitions": self.num_transitions}
