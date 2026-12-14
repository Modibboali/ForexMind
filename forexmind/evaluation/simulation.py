"""Frozen-agent, replayable simulation evaluation.

This module is an orchestration layer around the existing ``EvaluationRunner``
and ``ForexEnvironment``.  It does not implement market, execution, reward, or
portfolio logic of its own.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forexmind.data.splits import DEFAULT_INSTRUMENT_ORDER
from forexmind.dreamer.policy import DreamerAgent
from forexmind.dreamer.train_dreamer import load_configs
from forexmind.dreamer.trainer import DreamerTrainer
from forexmind.episodes.config import EpisodeConfig
from forexmind.episodes.sampler import EpisodeSampler, EpisodeSpec
from forexmind.evaluation.event_protocol import json_safe
from forexmind.evaluation.mt5_bridge import MT5FileBridge
from forexmind.evaluation.runner import EvaluationRunner
from forexmind.observation.encoder import EncoderConfig, ObservationEncoder
from forexmind.observation.window import WindowConfig
from forexmind.training.benchmark import load_checkpoint_policy
from forexmind.training.checkpoint import resolve_checkpoint
from forexmind.training.config import ExperimentConfig
from forexmind.training.data import DEFAULT_PROCESSED_DIR
from forexmind.training.dataset_mmap import resolve_dataset
from forexmind.training.policies import PolicyAgent
from forexmind.training.trainer import build_env_config


@dataclass(frozen=True)
class SimulationRequest:
    checkpoint: Path
    config_path: Path | None = None
    processed_dir: Path = DEFAULT_PROCESSED_DIR
    split: str = "test"
    instrument: str | None = None
    start_index: int | None = None
    start_date: str | None = None
    end_date: str | None = None
    horizon: int | None = None
    seed: int = 42
    deterministic: bool = True
    device: str = "cpu"
    events_path: Path = Path("runs/mt5/events.jsonl")
    control_path: Path | None = None
    steps_per_second: float = 0.0
    run_id: str = "simulation"


def _load_experiment(request: SimulationRequest, checkpoint_state: dict[str, Any]) -> ExperimentConfig:
    if request.config_path is not None:
        return ExperimentConfig.from_yaml(request.config_path)
    config = checkpoint_state.get("config", {})
    return ExperimentConfig.from_dict(config) if isinstance(config, dict) else ExperimentConfig()


def _episode_spec(
    dataset: Any,
    experiment: ExperimentConfig,
    request: SimulationRequest,
) -> EpisodeSpec:
    if request.end_date is not None and request.start_index is None and request.start_date is None:
        raise ValueError("--end-date requires --start-index or --start-date")
    instrument = request.instrument or (
        tuple(experiment.environment.instruments)[0]
        if experiment.environment.instruments
        else dataset.instruments[0]
    )
    instrument = instrument.upper()
    horizon = int(request.horizon or experiment.evaluation.eval_horizon or experiment.environment.horizon)
    context = int(experiment.environment.context_length)
    if request.start_index is None and request.start_date is None:
        spec_cfg = EpisodeConfig(
            split=request.split,
            horizon=horizon,
            context_length=context,
            seed=request.seed,
        )
        return EpisodeSampler(dataset, spec_cfg).sample(
            1, seed=request.seed, instruments=[instrument]
        )[0]

    data = dataset.load(instrument)
    timestamps = data.m5["timestamp"].to_numpy(dtype="datetime64[ns]")
    if request.start_index is not None:
        start = int(request.start_index)
    else:
        start = int(np.searchsorted(timestamps, np.datetime64(request.start_date), side="left"))
    if request.end_date is not None:
        if request.horizon is not None:
            raise ValueError("use either --horizon or --end-date, not both")
        end = int(np.searchsorted(timestamps, np.datetime64(request.end_date), side="right"))
        horizon = end - start
        if horizon <= 0:
            raise ValueError("end date must be after the start date")
    split = dataset.split(instrument, request.split)
    if start < split.first_index + context:
        raise ValueError(
            f"start {start} is before the {context}-bar context required by {request.split}"
        )
    if start + horizon > split.last_index:
        raise ValueError(f"start {start} + horizon {horizon} leaves the {request.split} split")
    return EpisodeSpec(
        instrument=instrument,
        split=request.split,
        start_index=start,
        end_index=start + horizon,
        horizon=horizon,
        context_length=context,
        seed=request.seed,
    )


def _load_agent(
    checkpoint: Path,
    checkpoint_state: dict[str, Any],
    experiment: ExperimentConfig,
    encoder: ObservationEncoder,
    *,
    deterministic: bool,
    device: str,
) -> tuple[Any, str]:
    algorithm = str(checkpoint_state.get("algorithm", "sac")).lower()
    if algorithm in {"ppo", "sac"}:
        policy, algorithm = load_checkpoint_policy(
            checkpoint, encoder.config.spec.encoded_shape[0], experiment.model
        )
        policy.to(device)
        return PolicyAgent(policy, algorithm, device=device, deterministic=deterministic), algorithm
    if algorithm in {"dreamer", "dreamerv3", "dreamer_v3"}:
        # Dreamer checkpoints carry the DreamerConfig independently from the
        # experiment YAML.  The config path is handled by the caller below.
        raise RuntimeError("Dreamer agent construction requires the DreamerConfig")
    raise ValueError(f"unsupported checkpoint algorithm {algorithm!r}; expected PPO, SAC, or DreamerV3")


class SimulationRunner:
    """Run one frozen agent episode and stream protocol events."""

    def run(self, request: SimulationRequest) -> dict[str, Any]:
        checkpoint = resolve_checkpoint(request.checkpoint)
        checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        experiment = _load_experiment(request, checkpoint_state)
        algorithm = str(checkpoint_state.get("algorithm", "sac")).lower()
        instruments = (request.instrument,) if request.instrument else (
            tuple(experiment.environment.instruments)
            if experiment.environment.instruments
            else DEFAULT_INSTRUMENT_ORDER
        )
        dataset, backend = resolve_dataset(
            processed_dir=request.processed_dir,
            instruments=tuple(instruments),
            backend=experiment.compute.dataset_backend,
        )
        env_config = build_env_config(experiment.environment)
        encoder = ObservationEncoder(
            EncoderConfig(
                context_length=experiment.environment.context_length,
                initial_balance=env_config.margin.initial_balance,
            )
        )
        window = WindowConfig(context_length=experiment.environment.context_length)
        if algorithm in {"dreamer", "dreamerv3", "dreamer_v3"}:
            _, dreamer_config, _ = load_configs(request.config_path)
            trainer = DreamerTrainer(dreamer_config)
            trainer.load(checkpoint)
            agent = DreamerAgent(
                trainer.world_model,
                trainer.actor,
                deterministic=request.deterministic,
            )
            algorithm = "dreamer"
        else:
            agent, algorithm = _load_agent(
                checkpoint,
                checkpoint_state,
                experiment,
                encoder,
                deterministic=request.deterministic,
                device=request.device,
            )
        spec = _episode_spec(dataset, experiment, request)
        runner = EvaluationRunner(dataset, env_config, encoder, window, capture_account_state=True)
        with MT5FileBridge(
            request.events_path,
            control_path=request.control_path,
            steps_per_second=request.steps_per_second,
        ) as bridge:
            trajectory = runner.run_episode(
                agent,
                spec,
                event_sink=bridge,
                playback=bridge.playback,
                run_id=request.run_id,
            )
        result = {
            "protocol": "forexmind.mt5.events",
            "algorithm": algorithm,
            "checkpoint": str(checkpoint),
            "dataset_backend": backend,
            "deterministic": request.deterministic,
            "spec": spec.to_dict(),
            "metrics": trajectory.metrics,
            "trajectory": trajectory.to_dict(include_curves=False),
            "events": str(request.events_path),
        }
        summary_path = request.events_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(json_safe(result), indent=2) + "\n", encoding="utf-8")
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a frozen ForexMind simulation and emit MT5 JSONL events.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--instrument", default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--start-date", default=None, help="ISO timestamp aligned to an M5 observation")
    parser.add_argument("--end-date", default=None, help="ISO end timestamp; alternative to --horizon")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--events", default="runs/mt5/events.jsonl")
    parser.add_argument("--control-file", default=None)
    parser.add_argument("--speed", type=float, default=0.0, help="Decision steps per second; 0 means no delay")
    parser.add_argument("--run-id", default="simulation")
    args = parser.parse_args()
    request = SimulationRequest(
        checkpoint=Path(args.checkpoint),
        config_path=Path(args.config) if args.config else None,
        processed_dir=Path(args.processed_dir),
        split=args.split,
        instrument=args.instrument,
        start_index=args.start_index,
        start_date=args.start_date,
        end_date=args.end_date,
        horizon=args.horizon,
        seed=args.seed,
        deterministic=not args.stochastic,
        device=args.device,
        events_path=Path(args.events),
        control_path=Path(args.control_file) if args.control_file else None,
        steps_per_second=args.speed,
        run_id=args.run_id,
    )
    print(json.dumps(json_safe(SimulationRunner().run(request)), indent=2))


if __name__ == "__main__":
    main()
