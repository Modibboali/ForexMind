"""Evaluate a frozen DreamerV3 checkpoint through ForexMind's shared runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forexmind.dreamer.policy import DreamerAgent
from forexmind.dreamer.trainer import DreamerTrainer
from forexmind.dreamer.train_dreamer import load_configs
from forexmind.episodes.config import EpisodeConfig
from forexmind.episodes.sampler import EpisodeSampler
from forexmind.evaluation.runner import EvaluationRunner
from forexmind.evaluation.sampled import sampled_report
from forexmind.observation.encoder import EncoderConfig, ObservationEncoder
from forexmind.observation.window import WindowConfig
from forexmind.training.data import DEFAULT_PROCESSED_DIR
from forexmind.training.dataset_mmap import resolve_dataset
from forexmind.training.trainer import build_env_config
from forexmind.data.splits import DEFAULT_INSTRUMENT_ORDER


def evaluate(checkpoint: str | Path, config_path: str | Path | None, *, processed_dir: str | Path, split: str, episodes: int, seed: int, horizon: int, stochastic: bool) -> dict[str, object]:
    experiment, dreamer_config, _ = load_configs(config_path)
    instruments = tuple(experiment.environment.instruments)
    dataset, backend = resolve_dataset(processed_dir=processed_dir, instruments=instruments or DEFAULT_INSTRUMENT_ORDER, backend=experiment.compute.dataset_backend)
    env_config = build_env_config(experiment.environment)
    encoder = ObservationEncoder(EncoderConfig(context_length=experiment.environment.context_length, initial_balance=env_config.margin.initial_balance))
    trainer = DreamerTrainer(dreamer_config)
    trainer.load(checkpoint)
    agent = DreamerAgent(trainer.world_model, trainer.actor, deterministic=not stochastic)
    episode_config = EpisodeConfig(split=split, horizon=horizon, context_length=experiment.environment.context_length, seed=seed)
    specs = EpisodeSampler(dataset, episode_config).sample(episodes, seed=seed)
    runner = EvaluationRunner(
        dataset,
        env_config,
        encoder,
        WindowConfig(context_length=episode_config.context_length),
        capture_account_state=True,
    )
    result = runner.run_agent(agent, specs)
    trajectories = [
        trajectory
        for values in result.trajectories_by_instrument.values()
        for trajectory in values
    ]
    metrics = sampled_report(trajectories, runner.periods_per_year(split))
    return {
        "algorithm": "dreamer",
        "checkpoint": str(checkpoint),
        "split": split,
        "episodes": len(trajectories),
        "mean_return": metrics["mean_episode_return"],
        "dataset_backend": backend,
        "deterministic": not stochastic,
        "steps_per_second": result.steps_per_second,
        "evaluation_wall_seconds": result.wall_seconds,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ForexMind DreamerV3")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--split", default="test")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=320)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint,
        args.config,
        processed_dir=args.processed_dir,
        split=args.split,
        episodes=args.episodes,
        seed=args.seed,
        horizon=args.horizon,
        stochastic=args.stochastic,
    )
    metrics = result["metrics"]
    print("=" * 60)
    print("DREAMER EVALUATION")
    print("=" * 60)
    for key in (
        "mean_episode_return",
        "median_episode_return",
        "mean_episode_log_return",
        "profitable_episode_fraction",
        "win_rate",
        "mean_executions_per_episode",
        "best_episode_return",
        "worst_episode_return",
    ):
        if key in metrics:
            print(f"  {key:<32} {metrics[key]}")
    print(f"  {'steps_per_second':<32} {result['steps_per_second']}")
    print("=" * 60)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
