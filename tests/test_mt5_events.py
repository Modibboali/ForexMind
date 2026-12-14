"""Tests for the replayable MT5 event protocol and simulation callbacks."""

from __future__ import annotations

from pathlib import Path

from forexmind.baselines import make_agent
from forexmind.config import default_config
from forexmind.episodes.config import EpisodeConfig
from forexmind.episodes.sampler import EpisodeSampler
from forexmind.evaluation.event_protocol import JsonlEventReader, JsonlEventWriter, make_event
from forexmind.evaluation.runner import EvaluationRunner
from forexmind.observation.encoder import EncoderConfig, ObservationEncoder
from forexmind.observation.window import WindowConfig

from tests.test_evaluation import _runner_dataset


def test_jsonl_event_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    event = make_event(
        "account",
        sequence=1,
        run_id="test",
        instrument="EURUSD",
        timestamp="2025-01-01T00:00:00",
        payload={"equity": 10000.0},
    )
    with JsonlEventWriter(path) as writer:
        writer(event)
    assert list(JsonlEventReader(path)) == [event]


def test_runner_emits_replayable_episode_events() -> None:
    dataset = _runner_dataset()
    env_config = default_config(
        initial_balance="10000",
        sizing_mode="fixed_units",
        fixed_units="10000",
    )
    encoder = ObservationEncoder(EncoderConfig(context_length=8, initial_balance="10000"))
    runner = EvaluationRunner(dataset, env_config, encoder, WindowConfig(context_length=8))
    spec = EpisodeSampler(
        dataset,
        EpisodeConfig(split="test", horizon=3, context_length=8, seed=1),
    ).sample(1, seed=1)[0]
    events: list[dict[str, object]] = []
    runner.run_episode(make_agent("flat"), spec, event_sink=events.append, run_id="probe")
    types = [str(event["event_type"]) for event in events]
    assert types[0] == "episode_start"
    assert types[-1] == "episode_end"
    assert types.count("decision") == 3
    assert types.count("account") == 3
