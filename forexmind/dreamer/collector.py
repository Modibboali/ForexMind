"""ForexMind episode collector for Dreamer (one instrument per episode)."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from forexmind.config import EnvironmentConfig
from forexmind.data.dataset import MarketDataset
from forexmind.data.splits import SplitDataset
from forexmind.environment import ForexEnvironment
from forexmind.episodes.config import EpisodeConfig
from forexmind.episodes.sampler import EpisodeSampler
from forexmind.observation.encoder import EncoderConfig, ObservationEncoder
from forexmind.observation.window import MarketWindowBuilder, WindowConfig
from forexmind.dreamer.replay import DreamerEpisode


class ActionPolicy(Protocol):
    def act(self, observation: np.ndarray, deterministic: bool = False) -> int: ...


class ForexMindDreamerCollector:
    """Collect complete episodes using the same sampler/environment as PPO."""

    def __init__(
        self,
        dataset: SplitDataset,
        env_config: EnvironmentConfig,
        episode_config: EpisodeConfig,
        encoder_config: EncoderConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.env_config = env_config
        self.episode_config = episode_config
        self.encoder = ObservationEncoder(encoder_config or EncoderConfig(context_length=episode_config.context_length))
        self.sampler = EpisodeSampler(dataset, episode_config)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.episodes = 0

    def _environment(self, instrument: str) -> ForexEnvironment:
        ds = MarketDataset()
        ds.add(self.dataset.load(instrument))
        return ForexEnvironment(ds, self.env_config, instrument=instrument)

    def collect_episode(self, policy: ActionPolicy | None = None, *, deterministic: bool = False, seed: int | None = None) -> DreamerEpisode:
        episode_seed = self.seed + self.episodes if seed is None else seed
        spec = self.sampler.sample(1, seed=episode_seed)[0]
        if policy is not None and hasattr(policy, "reset"):
            policy.reset()
        env = self._environment(spec.instrument)
        start, end = self.dataset.split_config.range(self.episode_config.split)
        builder = MarketWindowBuilder(spec.instrument, self.dataset.m5(spec.instrument), start, end, WindowConfig(self.episode_config.context_length))
        obs, _ = env.reset(seed=spec.seed, instrument=spec.instrument, start_index=spec.start_index, horizon=spec.horizon)
        current = self.encoder.encode(obs, builder.build(env.current_obs_index)).encoded
        observations = [current]
        actions: list[int] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        while True:
            action = int(policy.act(current, deterministic=deterministic)) if policy is not None else int(self.rng.integers(0, 10))
            if not 0 <= action < 10:
                raise ValueError(f"Dreamer policy returned invalid action {action}")
            next_obs, reward, done, timeout, _info = env.step(action)
            current = self.encoder.encode(next_obs, builder.build(env.current_obs_index)).encoded
            actions.append(action)
            rewards.append(float(reward))
            terminated.append(bool(done))
            truncated.append(bool(timeout))
            observations.append(current)
            if done or timeout:
                break
        self.episodes += 1
        episode = DreamerEpisode(np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.int64), np.asarray(rewards, dtype=np.float32), np.asarray(terminated, dtype=bool), np.asarray(truncated, dtype=bool), spec.instrument)
        episode.validate()
        return episode
