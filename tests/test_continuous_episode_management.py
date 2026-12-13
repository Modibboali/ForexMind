"""Focused regression tests for continuous episodes and sampled capital."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from forexmind.config import (
    EnvironmentConfig,
    ExecutionConfig,
    MarginConfig,
    PositionSizingConfig,
    RewardConfig,
    default_config,
)
from forexmind.data.dataset import InstrumentData, MarketDataset
from forexmind.environment import ForexEnvironment
from forexmind.observation.encoder import EncoderConfig, ObservationEncoder
from forexmind.observation.window import MarketWindowBuilder, WindowConfig

from tests.synthetic import ladder_m1


def _env(*, horizon: int = 8, **kwargs: object) -> ForexEnvironment:
    closes = [1.10, 1.10, 1.12, 1.12, 1.10, 1.10, 1.11, 1.11, 1.10]
    ds = MarketDataset()
    m1_prices = [value for value in closes for _ in range(5)]
    ds.add(InstrumentData.from_m1("EURUSD", ladder_m1("2025-01-06 00:00", m1_prices)))
    config = EnvironmentConfig(
        execution=ExecutionConfig(spread_value=0.0),
        margin=MarginConfig(initial_balance=Decimal("10000"), leverage=Decimal("100")),
        sizing=PositionSizingConfig(mode="fixed_units", fixed_units=Decimal("10000")),
        max_episode_steps=horizon,
        **kwargs,
    )
    env = ForexEnvironment(ds, config)
    env.reset(seed=0, start_index=0, horizon=horizon)
    return env


def test_defaults_use_continuous_320_step_episodes() -> None:
    assert default_config().max_episode_steps == 320
    assert default_config().reward.episodic_trade_reward_enabled is False


def test_close_is_a_trade_outcome_not_episode_termination() -> None:
    env = _env(horizon=8)
    env.step(9)  # open long
    env.step(0)  # hold through the rise
    _obs, reward, terminated, truncated, info = env.step(1)  # close
    assert reward != 0.0
    assert not terminated and not truncated
    assert info["position"] == "flat"
    assert info["completed_trades"] == 1

    _obs, _reward, terminated, truncated, info = env.step(9)  # new trade
    assert not terminated and not truncated
    assert info["position"] == "long"


def test_time_limit_truncates_and_closes_open_position() -> None:
    env = _env(horizon=2)
    env.step(9)
    _obs, reward, terminated, truncated, info = env.step(0)
    assert not terminated and truncated
    assert reward != 0.0
    assert info["position"] == "flat"
    assert info["termination_reason"] == "timeout_open_position"


def test_no_trade_time_limit_is_truncation_with_idle_penalty() -> None:
    env = _env(horizon=2)
    _obs, _reward, _terminated, _truncated, _info = env.step(1)
    _obs, reward, terminated, truncated, info = env.step(1)
    assert not terminated and truncated
    assert reward == pytest.approx(-0.001)
    assert info["termination_reason"] == "timeout_no_trade"


def test_legacy_single_trade_mode_remains_explicit() -> None:
    env = _env(
        horizon=8,
        reward=RewardConfig(episodic_trade_reward_enabled=True),
    )
    env.step(9)
    env.step(0)
    _obs, _reward, terminated, truncated, _info = env.step(1)
    assert terminated and not truncated


def test_initial_balance_is_seeded_once_per_episode() -> None:
    kwargs = dict(
        initial_balance_min=Decimal("5"),
        initial_balance_max=Decimal("1000"),
        initial_balance_sampling="log_uniform",
    )
    env1 = _env(**kwargs)
    env2 = _env(**kwargs)
    _obs1, info1 = env1.reset(seed=123, start_index=0, horizon=4)
    _obs2, info2 = env2.reset(seed=123, start_index=0, horizon=4)
    assert info1["initial_balance"] == info2["initial_balance"]
    assert Decimal("5") <= info1["initial_balance"] <= Decimal("1000")
    before = info1["initial_balance"]
    _obs1, _reward, _terminated, _truncated, info1 = env1.step(9)
    assert info1["initial_balance"] == before


def test_account_normalization_keeps_ten_finite_features() -> None:
    env = _env(
        initial_balance_min=Decimal("5"),
        initial_balance_max=Decimal("1000"),
        initial_balance_sampling="log_uniform",
    )
    obs, _info = env.reset(seed=7, start_index=0, horizon=4)
    builder = MarketWindowBuilder(
        "EURUSD", env._m5, 0, len(env._m5), WindowConfig(context_length=4)
    )
    encoded = ObservationEncoder(EncoderConfig(context_length=4)).encode(
        obs, builder.build(0)
    )
    assert encoded.account.shape == (10,)
    assert np.isfinite(encoded.account).all()
