"""Train DreamerV3 on ForexMind episodes.

The Dreamer loop uses the same progress, metric, checkpoint and validation
conventions as PPO/SAC. Complete episodes can be collected by CPU worker
processes while the learner updates the world model and actor/critic.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from forexmind.data.splits import DEFAULT_INSTRUMENT_ORDER
from forexmind.dreamer.collector import ForexMindDreamerCollector, ParallelDreamerCollector
from forexmind.dreamer.config import DreamerConfig
from forexmind.dreamer.policy import DreamerAgent
from forexmind.dreamer.replay import DreamerEpisode, EpisodeReplayBuffer
from forexmind.dreamer.trainer import DreamerTrainer
from forexmind.episodes.config import EpisodeConfig
from forexmind.episodes.sampler import EpisodeSampler, EpisodeSpec
from forexmind.evaluation.runner import EvaluationRunner
from forexmind.evaluation.sampled import sampled_report
from forexmind.observation.encoder import EncoderConfig, ObservationEncoder
from forexmind.observation.window import WindowConfig
from forexmind.training.config import ExperimentConfig
from forexmind.training.data import DEFAULT_PROCESSED_DIR
from forexmind.training.dataset_mmap import resolve_dataset
from forexmind.training.metrics import MetricStore, TrainerLogger
from forexmind.training.progress import make_progress_bar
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


def _json_safe(value: Any) -> Any:
    """Convert NumPy/Torch scalar containers to ordinary JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _worker_count(experiment: ExperimentConfig) -> int:
    """Resolve the Dreamer collector worker count."""
    configured = experiment.compute.num_workers
    if isinstance(configured, str) and configured.lower() == "auto":
        return max(1, (os.cpu_count() or 1) - 1)
    return max(1, int(configured))


def _configure_torch_threads(experiment: ExperimentConfig, workers: int) -> int:
    """Configure learner threads without multiplying worker BLAS threads."""
    cpu_count = os.cpu_count() or 1
    requested = experiment.compute.torch_threads
    if requested is None:
        requested = cpu_count
    learner_threads = max(1, min(int(requested), max(1, cpu_count - workers)))
    torch.set_num_threads(learner_threads)
    if experiment.compute.torch_interop_threads is not None:
        try:
            torch.set_num_interop_threads(max(1, int(experiment.compute.torch_interop_threads)))
        except RuntimeError:
            pass
    return learner_threads


def _validation_specs(dataset: Any, experiment: ExperimentConfig) -> list[EpisodeSpec]:
    cfg = EpisodeConfig(
        split="validation",
        horizon=experiment.evaluation.eval_horizon,
        context_length=experiment.environment.context_length,
        seed=experiment.evaluation.eval_seed,
    )
    return EpisodeSampler(dataset, cfg).sample_non_overlapping(
        experiment.evaluation.validation_episodes,
        seed=experiment.evaluation.eval_seed,
        split="validation",
    )


def _evaluate_validation(
    trainer: DreamerTrainer,
    runner: EvaluationRunner,
    specs: list[EpisodeSpec],
) -> dict[str, Any]:
    """Evaluate the current Dreamer policy with the shared evaluation runner."""
    world_training = trainer.world_model.training
    actor_training = trainer.actor.training
    trainer.world_model.eval()
    trainer.actor.eval()
    try:
        agent = DreamerAgent(trainer.world_model, trainer.actor, deterministic=True)
        evaluation = runner.run_agent(agent, specs)
        trajectories = [
            trajectory
            for values in evaluation.trajectories_by_instrument.values()
            for trajectory in values
        ]
        metrics = sampled_report(trajectories, runner.periods_per_year("validation"))
        metrics["steps_per_second"] = evaluation.steps_per_second
        metrics["evaluation_wall_seconds"] = evaluation.wall_seconds
        return _json_safe(metrics)
    finally:
        trainer.world_model.train(world_training)
        trainer.actor.train(actor_training)


def _training_fields(
    *,
    env_steps: int,
    updates: int,
    episodes: int,
    batch_episodes: list[DreamerEpisode],
    metrics: dict[str, float],
    collect_seconds: float,
) -> dict[str, Any]:
    transitions = sum(len(episode) for episode in batch_episodes)
    returns = [float(np.sum(episode.rewards)) for episode in batch_episodes]
    lengths = [len(episode) for episode in batch_episodes]
    fields: dict[str, Any] = {
        "Environment steps": f"{env_steps:,}",
        "Gradient updates": f"{updates:,}",
        "Training episodes": f"{episodes:,}",
        "Batch episodes": len(batch_episodes),
        "Recent mean reward": float(np.mean(returns)) if returns else 0.0,
        "Recent mean episode length": float(np.mean(lengths)) if lengths else 0.0,
        "Collection steps/sec": transitions / collect_seconds if collect_seconds > 0 else 0.0,
    }
    fields.update(metrics)
    return fields


def _print_training_metrics(logger: TrainerLogger, fields: dict[str, Any]) -> None:
    visible = {
        key: fields[key]
        for key in (
            "Environment steps",
            "Gradient updates",
            "Training episodes",
            "Recent mean reward",
            "Recent mean episode length",
            "Collection steps/sec",
            "world_model_loss",
            "reward_loss",
            "continuation_loss",
            "kl",
            "actor_loss",
            "critic_loss",
            "mean_return",
        )
        if key in fields
    }
    logger.progress_block("DREAMER TRAINING PROGRESS", visible)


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
    selected_instruments = instruments or DEFAULT_INSTRUMENT_ORDER
    dataset, backend = resolve_dataset(
        processed_dir=processed_dir,
        instruments=selected_instruments,
        backend=experiment.compute.dataset_backend,
    )
    env_config = build_env_config(experiment.environment)
    encoder_config = EncoderConfig(
        context_length=experiment.environment.context_length,
        initial_balance=env_config.margin.initial_balance,
    )
    episode_config = EpisodeConfig(
        split=experiment.environment.split,
        horizon=experiment.environment.horizon,
        context_length=experiment.environment.context_length,
        seed=experiment.compute.seed,
    )
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger = TrainerLogger()
    metric_store = MetricStore()
    trainer = DreamerTrainer(dreamer_config)
    if resume is not None:
        trainer.load(resume)

    workers = _worker_count(experiment)
    learner_threads = _configure_torch_threads(experiment, workers)
    use_processes = experiment.compute.collect_backend == "process" and workers > 1
    print(
        "Dreamer runtime: "
        f"device={dreamer_config.device} dataset_backend={backend} "
        f"collector={'process' if use_processes else 'sync'} "
        f"workers={workers if use_processes else 1} learner_threads={learner_threads}",
        flush=True,
    )

    serial_collector: ForexMindDreamerCollector | None = None
    parallel_collector: ParallelDreamerCollector | None = None
    if use_processes:
        parallel_collector = ParallelDreamerCollector(
            processed_dir=str(processed_dir),
            instruments=selected_instruments,
            env_config=env_config,
            episode_config=episode_config,
            encoder_config=encoder_config,
            dreamer_config=dreamer_config,
            seed=experiment.compute.seed,
            num_workers=workers,
            dataset_backend=experiment.compute.dataset_backend,
        )
    else:
        serial_collector = ForexMindDreamerCollector(
            dataset,
            env_config,
            episode_config,
            encoder_config,
            experiment.compute.seed,
        )

    replay = EpisodeReplayBuffer(
        dreamer_config.replay_capacity,
        dreamer_config.sequence_length,
        experiment.compute.seed,
    )
    target = int(max_env_steps if max_env_steps is not None else experiment.training.total_env_steps)
    env_steps = 0
    updates = 0
    episodes = 0
    last_metrics: dict[str, float] = {}
    validation_history: list[dict[str, Any]] = []
    best_validation_score = -float("inf")
    policy: DreamerAgent | None = None

    validation_runner: EvaluationRunner | None = None
    validation_specs: list[EpisodeSpec] = []
    if experiment.logging.evaluate_every_env_steps > 0 and experiment.evaluation.validation_episodes > 0:
        validation_runner = EvaluationRunner(
            dataset,
            env_config,
            ObservationEncoder(encoder_config),
            WindowConfig(context_length=episode_config.context_length),
            capture_account_state=True,
        )
        validation_specs = _validation_specs(dataset, experiment)

    log_interval = max(1, experiment.logging.log_every_env_steps)
    eval_interval = max(1, experiment.logging.evaluate_every_env_steps)
    checkpoint_interval = max(1, experiment.logging.checkpoint_every_env_steps)
    next_log = log_interval
    next_eval = eval_interval
    next_checkpoint = checkpoint_interval
    started = time.perf_counter()
    if resume is None:
        trainer.save(checkpoint_dir / "step_0.pt")
    bar = make_progress_bar(target, desc="DREAMER training", unit=" env steps")
    try:
        with bar:
            while env_steps < target:
                if parallel_collector is not None:
                    if policy is None:
                        parallel_collector.clear_policy()
                    else:
                        parallel_collector.set_policy(trainer.world_model, trainer.actor)
                    collection_started = time.perf_counter()
                    batch_episodes = parallel_collector.collect(deterministic=False)
                else:
                    assert serial_collector is not None
                    collection_started = time.perf_counter()
                    batch_episodes = [serial_collector.collect_episode(policy, deterministic=False)]
                collect_seconds = time.perf_counter() - collection_started

                for episode in batch_episodes:
                    replay.add(episode)
                    env_steps += len(episode)
                    episodes += 1
                    batch = replay.sample(dreamer_config.batch_size)
                    last_metrics = trainer.update(batch)
                    updates += 1
                    policy = DreamerAgent(trainer.world_model, trainer.actor, deterministic=False)

                fields = _training_fields(
                    env_steps=env_steps,
                    updates=updates,
                    episodes=episodes,
                    batch_episodes=batch_episodes,
                    metrics=last_metrics,
                    collect_seconds=collect_seconds,
                )
                metric_store.record(
                    env_steps=env_steps,
                    gradient_updates=updates,
                    episodes=episodes,
                    batch_episodes=len(batch_episodes),
                    mean_episode_reward=float(np.mean([np.sum(e.rewards) for e in batch_episodes])),
                    mean_episode_length=float(np.mean([len(e) for e in batch_episodes])),
                    collection_steps_per_second=fields["Collection steps/sec"],
                    **last_metrics,
                )
                batch_steps = sum(len(episode) for episode in batch_episodes)
                bar.update(batch_steps)
                bar.set_postfix(
                    updates=f"{updates:,}",
                    wm=f"{last_metrics.get('world_model_loss', 0.0):+.4f}",
                    reward=f"{last_metrics.get('mean_return', 0.0):+.4f}",
                )

                if env_steps >= next_log:
                    _print_training_metrics(logger, fields)
                    next_log += log_interval

                if validation_runner is not None and env_steps >= next_eval:
                    validation = _evaluate_validation(trainer, validation_runner, validation_specs)
                    validation_entry = {"env_steps": env_steps, "gradient_updates": updates, **validation}
                    validation_history.append(validation_entry)
                    metric_store.record(
                        env_steps=env_steps,
                        gradient_updates=updates,
                        validation_mean_episode_return=float(validation.get("mean_episode_return", 0.0)),
                        validation_mean_episode_log_return=float(validation.get("mean_episode_log_return", 0.0)),
                        validation_win_rate=float(validation.get("win_rate", 0.0)),
                        validation_profitable_episode_fraction=float(validation.get("profitable_episode_fraction", 0.0)),
                    )
                    logger.progress_block(
                        "DREAMER VALIDATION",
                        {
                            "Environment steps": f"{env_steps:,}",
                            "Episodes": validation.get("episode_count", 0),
                            "Mean episode return": validation.get("mean_episode_return", 0.0),
                            "Mean episode log return": validation.get("mean_episode_log_return", 0.0),
                            "Profitable episode fraction": validation.get("profitable_episode_fraction", 0.0),
                            "Win rate": validation.get("win_rate", 0.0),
                            "Mean executions/episode": validation.get("mean_executions_per_episode", 0.0),
                            "Steps/sec": validation.get("steps_per_second", 0.0),
                        },
                    )
                    score = float(validation.get("mean_episode_log_return", -float("inf")))
                    if score > best_validation_score:
                        best_validation_score = score
                        trainer.save(checkpoint_dir / "best.pt")
                    next_eval += eval_interval

                if env_steps >= next_checkpoint:
                    trainer.save(checkpoint_dir / f"step_{env_steps}.pt")
                    next_checkpoint += checkpoint_interval

        trainer.save(checkpoint_dir / "final.pt")
        summary = {
            "status": "completed",
            "algorithm": "dreamer",
            "env_steps": env_steps,
            "gradient_updates": updates,
            "episodes": episodes,
            "replay_transitions": replay.num_transitions,
            "dataset_backend": backend,
            "collector_backend": "process" if use_processes else "sync",
            "collector_workers": workers if use_processes else 1,
            "learner_threads": learner_threads,
            "config": dreamer_config.to_dict(),
            "last_metrics": last_metrics,
            "validation_history": validation_history,
            "best_validation_score": best_validation_score if np.isfinite(best_validation_score) else None,
            "checkpoint": str(checkpoint_dir / "final.pt"),
            "wall_seconds": time.perf_counter() - started,
        }
        (run_path / "validation_history.json").write_text(json.dumps(_json_safe(validation_history), indent=2), encoding="utf-8")
        (run_path / "training_summary.json").write_text(json.dumps(_json_safe(summary), indent=2), encoding="utf-8")
        return summary
    except BaseException:
        try:
            trainer.save(checkpoint_dir / f"rescue_step_{env_steps}.pt")
        except Exception:
            pass
        (run_path / "training_summary.json").write_text(
            json.dumps(
                _json_safe(
                    {
                        "status": "interrupted",
                        "algorithm": "dreamer",
                        "env_steps": env_steps,
                        "gradient_updates": updates,
                        "episodes": episodes,
                        "last_metrics": last_metrics,
                    }
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        raise
    finally:
        metric_store.to_csv(run_path / "learning_curve.csv")
        metric_store.to_jsonl(run_path / "training_log.jsonl")
        if parallel_collector is not None:
            parallel_collector.close()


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
