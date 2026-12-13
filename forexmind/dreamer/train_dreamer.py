"""Train DreamerV3 on ForexMind episodes.

Example::

    python -m forexmind.dreamer.train_dreamer --config configs/dreamer_smoke.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from forexmind.dreamer.collector import ForexMindDreamerCollector
from forexmind.dreamer.config import DreamerConfig
from forexmind.dreamer.replay import EpisodeReplayBuffer
from forexmind.dreamer.trainer import DreamerTrainer
from forexmind.data.splits import DEFAULT_INSTRUMENT_ORDER
from forexmind.observation.encoder import EncoderConfig
from forexmind.episodes.config import EpisodeConfig
from forexmind.training.config import ExperimentConfig
from forexmind.training.data import DEFAULT_PROCESSED_DIR
from forexmind.training.dataset_mmap import resolve_dataset
from forexmind.training.trainer import build_env_config


def load_configs(path: str | Path | None) -> tuple[ExperimentConfig, DreamerConfig, dict[str, Any]]:
    data: dict[str, Any] = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    experiment = ExperimentConfig.from_dict(data)
    environment = experiment.environment
    encoder = EncoderConfig(context_length=environment.context_length)
    dreamer = DreamerConfig.from_encoder_config(encoder, **dict(data.get("dreamer", {})))
    return experiment, dreamer, data


def train(
    experiment: ExperimentConfig,
    dreamer_config: DreamerConfig,
    *,
    run_dir: str | Path,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    max_env_steps: int | None = None,
    resume: str | Path | None = None,
) -> dict[str, Any]:
    instruments = tuple(experiment.environment.instruments)
    dataset, backend = resolve_dataset(
        processed_dir=processed_dir,
        instruments=instruments or DEFAULT_INSTRUMENT_ORDER,
        backend=experiment.compute.dataset_backend,
    )
    env_config = build_env_config(experiment.environment)
    encoder_config = EncoderConfig(context_length=experiment.environment.context_length, initial_balance=env_config.margin.initial_balance)
    episode_config = EpisodeConfig(split=experiment.environment.split, horizon=experiment.environment.horizon, context_length=experiment.environment.context_length, seed=experiment.compute.seed)
    collector = ForexMindDreamerCollector(dataset, env_config, episode_config, encoder_config, experiment.compute.seed)
    replay = EpisodeReplayBuffer(dreamer_config.replay_capacity, dreamer_config.sequence_length, experiment.compute.seed)
    trainer = DreamerTrainer(dreamer_config)
    if resume is not None:
        trainer.load(resume)
    run_path = Path(run_dir)
    checkpoint_dir = run_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = int(max_env_steps if max_env_steps is not None else experiment.training.total_env_steps)
    env_steps = 0
    updates = 0
    metrics: dict[str, float] = {}
    policy = None
    from forexmind.dreamer.policy import DreamerAgent
    while env_steps < target:
        episode = collector.collect_episode(policy, deterministic=False)
        replay.add(episode)
        env_steps += len(episode)
        policy = DreamerAgent(trainer.world_model, trainer.actor)
        if replay.num_transitions > 0:
            batch = replay.sample(dreamer_config.batch_size)
            metrics = trainer.update(batch)
            updates += 1
        if env_steps >= target or env_steps % max(1, experiment.logging.checkpoint_every_env_steps) < len(episode):
            trainer.save(checkpoint_dir / f"step_{env_steps}.pt")
    trainer.save(checkpoint_dir / "final.pt")
    summary = {
        "status": "completed",
        "algorithm": "dreamer",
        "env_steps": env_steps,
        "gradient_updates": updates,
        "episodes": collector.episodes,
        "replay_transitions": replay.num_transitions,
        "dataset_backend": backend,
        "config": dreamer_config.to_dict(),
        "last_metrics": metrics,
        "checkpoint": str(checkpoint_dir / "final.pt"),
    }
    run_path.mkdir(parents=True, exist_ok=True)
    (run_path / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ForexMind DreamerV3")
    parser.add_argument("--config", default=None)
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--run-dir", default="runs/dreamer_run")
    parser.add_argument("--max-env-steps", type=int, default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    experiment, dreamer_config, _ = load_configs(args.config)
    print(json.dumps(train(experiment, dreamer_config, run_dir=args.run_dir, processed_dir=args.processed_dir, max_env_steps=args.max_env_steps, resume=args.resume), indent=2, default=str))


if __name__ == "__main__":
    main()
