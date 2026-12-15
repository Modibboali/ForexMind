"""ForexMind episode collector for Dreamer (one instrument per episode)."""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import replace
from typing import Any, Protocol, cast

import numpy as np
import torch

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


def _dreamer_worker_main(config: dict[str, Any], q_in: Any, q_out: Any) -> None:  # pragma: no cover - exercised in subprocesses
    """Collect episodes in one CPU worker process.

    Each worker owns its environment, dataset view, recurrent policy state and
    one Torch thread.  The learner sends a fresh model snapshot between
    collection rounds, which keeps collection parallel without sharing mutable
    RSSM state between processes.
    """
    # One thread per worker avoids ``workers x BLAS threads`` oversubscription.
    torch.set_num_threads(1)
    worker_id = int(config["worker_id"])
    try:
        from forexmind.dreamer.actor import DreamerActor
        from forexmind.dreamer.config import DreamerConfig
        from forexmind.dreamer.policy import DreamerAgent
        from forexmind.dreamer.world_model import DreamerWorldModel
        from forexmind.training.dataset_mmap import resolve_dataset

        dataset, _ = resolve_dataset(
            processed_dir=config["processed_dir"],
            instruments=tuple(config["instruments"]),
            backend=config["dataset_backend"],
        )
        episode_config = cast(Any, config["episode_config"])
        env_config = cast(Any, config["env_config"])
        encoder_config = cast(Any, config["encoder_config"])
        collector = ForexMindDreamerCollector(
            dataset,
            env_config,
            episode_config,
            encoder_config,
            seed=int(config["seed"]) + worker_id * 1_000_000,
        )

        # Collection inference is always CPU-side.  This is deliberate when
        # the learner uses CUDA: workers should not fight the learner for GPU
        # memory or serialize GPU kernels.
        worker_dreamer_config = replace(
            cast(DreamerConfig, config["dreamer_config"]), device="cpu"
        )
        world_model = DreamerWorldModel(worker_dreamer_config)
        actor = DreamerActor(worker_dreamer_config)
        world_model.eval()
        actor.eval()
        policy: Any | None = None

        while True:
            message = q_in.get()
            if message is None:
                break
            kind = message[0]
            if kind == "set_policy":
                world_model.load_state_dict(message[1])
                actor.load_state_dict(message[2])
                policy = DreamerAgent(world_model, actor, deterministic=False)
            elif kind == "clear_policy":
                policy = None
            elif kind == "collect":
                episode = collector.collect_episode(
                    policy,
                    deterministic=bool(message[1]),
                )
                q_out.put(("episode", episode))
            else:  # pragma: no cover - defensive worker protocol check
                raise ValueError(f"unknown Dreamer worker message {kind!r}")
    except BaseException as exc:  # return the original failure to the learner
        q_out.put(("error", worker_id, repr(exc)))
        raise


class ParallelDreamerCollector:
    """Parallel complete-episode collector for Dreamer.

    Dreamer updates remain on the learner process, while independent market
    episodes are collected concurrently.  A policy snapshot is broadcast at
    the start of each collection round; every worker resets its recurrent state
    for every episode, so no hidden state crosses episode boundaries.
    """

    def __init__(
        self,
        *,
        processed_dir: str,
        instruments: tuple[str, ...],
        env_config: EnvironmentConfig,
        episode_config: EpisodeConfig,
        encoder_config: EncoderConfig,
        dreamer_config: object,
        seed: int,
        num_workers: int,
        dataset_backend: str = "auto",
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self._ctx = mp.get_context("spawn")
        self._q_in: list[Any] = []
        self._q_out: list[Any] = []
        self._processes: list[Any] = []
        worker_config = {
            "processed_dir": str(processed_dir),
            "instruments": list(instruments),
            "env_config": env_config,
            "episode_config": episode_config,
            "encoder_config": encoder_config,
            "dreamer_config": dreamer_config,
            "seed": int(seed),
            "dataset_backend": dataset_backend,
        }
        for worker_id in range(self.num_workers):
            q_in = self._ctx.Queue()
            q_out = self._ctx.Queue()
            process = self._ctx.Process(
                target=_dreamer_worker_main,
                args=(dict(worker_config, worker_id=worker_id), q_in, q_out),
            )
            process.start()
            self._q_in.append(q_in)
            self._q_out.append(q_out)
            self._processes.append(process)
        print(
            "[dreamer-collector] process backend started "
            f"configured_workers={self.num_workers} "
            f"worker_pids={self.worker_pids}",
            flush=True,
        )

    @property
    def worker_pids(self) -> list[int]:
        return [int(p.pid) for p in self._processes if p.pid is not None]

    @property
    def alive_workers(self) -> int:
        return sum(1 for p in self._processes if p.is_alive())

    def set_policy(self, world_model: torch.nn.Module, actor: torch.nn.Module) -> None:
        world_state = {
            key: value.detach().cpu() for key, value in world_model.state_dict().items()
        }
        actor_state = {
            key: value.detach().cpu() for key, value in actor.state_dict().items()
        }
        for q_in in self._q_in:
            q_in.put(("set_policy", world_state, actor_state))

    def clear_policy(self) -> None:
        for q_in in self._q_in:
            q_in.put(("clear_policy",))

    def collect(self, *, deterministic: bool = False) -> list[DreamerEpisode]:
        for q_in in self._q_in:
            q_in.put(("collect", deterministic))
        episodes: list[DreamerEpisode] = []
        for q_out in self._q_out:
            message = q_out.get()
            if message[0] == "error":
                raise RuntimeError(
                    f"Dreamer collector worker {message[1]} failed: {message[2]}"
                )
            if message[0] != "episode":
                raise RuntimeError(f"unexpected Dreamer collector message: {message!r}")
            episodes.append(cast(DreamerEpisode, message[1]))
        return episodes

    def close(self) -> None:
        for q_in in self._q_in:
            q_in.put(None)
        for process in self._processes:
            process.join(timeout=30)
        for q_in, q_out in zip(self._q_in, self._q_out):
            q_in.close()
            q_out.close()
        print(
            "[dreamer-collector] process backend stopped "
            f"alive_workers={self.alive_workers}",
            flush=True,
        )
