"""Evaluation runner (Phase 2).

A single reusable evaluator drives every baseline through the identical
protocol::

    reset agent -> reset env -> observe -> act -> step -> record

The evaluator never touches internal environment state except through the
documented ``info`` interface.  It builds causal encoded observations from the
market window + account/time state, so agents only ever see the current
observation.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, cast

import numpy as np

from forexmind.baselines.base import TradingAgent
from forexmind.config import EnvironmentConfig
from forexmind.data.dataset import MarketDataset
from forexmind.data.splits import SplitDataset
from forexmind.environment import ForexEnvironment
from forexmind.episodes.sampler import EpisodeSpec
from forexmind.episodes.trajectory import Trajectory
from forexmind.evaluation.metrics import compute_metrics
from forexmind.evaluation.event_protocol import make_event
from forexmind.observation.encoder import ObservationEncoder
from forexmind.observation.window import MarketWindowBuilder, WindowConfig


def _to_float(value: object, default: float = 0.0) -> float:
    """Coerce an ``info`` value to float, falling back when it is missing."""
    if value is None:
        return float(default)
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float(default)


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation-level configuration (serializable)."""

    split: str = "test"
    episodes: int = 100
    seed: int = 42
    horizon: int = 320
    context_length: int = 64
    periods_per_year: float | None = None  # None = "auto" from split data
    save_curves: bool = True  # store equity/timestamps in reports

    def to_dict(self) -> dict[str, object]:
        return {
            "split": self.split,
            "episodes": self.episodes,
            "seed": self.seed,
            "horizon": self.horizon,
            "context_length": self.context_length,
            "periods_per_year": self.periods_per_year,
            "save_curves": self.save_curves,
        }


@dataclass
class AgentEvaluation:
    """Results of one agent over a set of episodes."""

    agent_name: str
    config: object
    trajectories_by_instrument: dict[str, list[Trajectory]] = field(default_factory=dict)
    wall_seconds: float = 0.0
    steps_per_second: float = 0.0
    seed: int | None = None  # agent-level seed (e.g. per-seed random runs)

    def n_episodes(self) -> int:
        return sum(len(v) for v in self.trajectories_by_instrument.values())


class EvaluationRunner:
    """Reusable evaluator.  Environment and window builders are cached per
    instrument so large datasets are loaded once."""

    def __init__(
        self,
        dataset: SplitDataset,
        env_config: EnvironmentConfig,
        encoder: ObservationEncoder,
        window_config: WindowConfig | None = None,
        *,
        capture_account_state: bool = False,
    ) -> None:
        self.dataset = dataset
        self.env_config = env_config
        self.encoder = encoder
        self.capture_account_state = capture_account_state
        self.window_config = window_config or WindowConfig(
            context_length=encoder.config.context_length
        )
        self._envs: dict[str, ForexEnvironment] = {}
        self._builders: dict[tuple[str, str], MarketWindowBuilder] = {}
        self._ppy_cache: dict[str, float] = {}

    # -- factories ------------------------------------------------------------

    def make_env(self, instrument: str) -> ForexEnvironment:
        if instrument not in self._envs:
            data = self.dataset.load(instrument)
            ds = MarketDataset()
            ds.add(data)
            self._envs[instrument] = ForexEnvironment(ds, self.env_config, instrument=instrument)
        return self._envs[instrument]

    def window_builder(self, instrument: str, split: str) -> MarketWindowBuilder:
        key = (instrument, split)
        if key not in self._builders:
            data = self.dataset.load(instrument)
            start, end = self.dataset.split_config.range(split)
            self._builders[key] = MarketWindowBuilder(
                instrument, data.m5, start, end, self.window_config
            )
        return self._builders[key]

    def periods_per_year(self, split: str) -> float:
        if split not in self._ppy_cache:
            self._ppy_cache[split] = self.dataset.periods_per_year(split)
        return self._ppy_cache[split]

    # -- episode execution ----------------------------------------------------

    def run_episode(
        self,
        agent: TradingAgent,
        spec: EpisodeSpec,
        *,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        playback: Any | None = None,
        run_id: str = "simulation",
    ) -> Trajectory:
        env = self.make_env(spec.instrument)
        builder = self.window_builder(spec.instrument, spec.split)
        agent.reset(spec.seed)

        sequence = 0

        def emit(event_type: str, timestamp: object, payload: dict[str, Any]) -> None:
            nonlocal sequence
            if event_sink is None:
                return
            event_sink(
                make_event(
                    event_type,
                    sequence=sequence,
                    run_id=run_id,
                    instrument=spec.instrument,
                    timestamp=timestamp,
                    payload=payload,
                )
            )
            sequence += 1

        obs, info = env.reset(
            seed=spec.seed,
            instrument=spec.instrument,
            start_index=spec.start_index,
            horizon=spec.horizon,
        )
        initial_equity = _to_float(info["equity"])
        # The environment may sample starting capital per episode.
        initial_balance = _to_float(info.get("initial_balance"), initial_equity)
        initial_timestamp = str(obs.timestamp)
        account_history: list[dict[str, float]] = []

        timestamps: list[np.datetime64] = []
        actions: list[float] = []
        rewards: list[float] = []
        log_returns: list[float] = []
        equity = [initial_equity]
        positions: list[float] = []
        trade_log: list[dict[str, object]] = []
        action_indices: list[int] = []
        action_diagnostics: list[dict] = []
        prev_units = _to_float(info["position_units"])

        emit(
            "episode_start",
            obs.timestamp,
            {
                "split": spec.split,
                "start_index": spec.start_index,
                "horizon": spec.horizon,
                "initial_balance": initial_balance,
                "initial_equity": initial_equity,
                "account_currency": info.get("account_currency", "USD"),
            },
        )

        for step in range(spec.horizon):
            if playback is not None:
                playback.before_step()
            window = builder.build(env.current_obs_index)
            encoded = self.encoder.encode(obs, window)
            market_bar = obs.market_window[-1]
            emit(
                "market",
                market_bar.timestamp,
                {
                    "step": step,
                    "open": market_bar.open,
                    "high": market_bar.high,
                    "low": market_bar.low,
                    "close": market_bar.close,
                    "volume": None,
                },
            )
            if hasattr(agent, "set_action_mask"):
                agent.set_action_mask(env.action_masks())
            action = agent.act(encoded)
            action_index = getattr(agent, "last_action_index", None)
            action_name = None
            if action_index is not None:
                from forexmind.environment.actions import ACTION_NAMES

                action_name = ACTION_NAMES[int(action_index)]
            emit(
                "decision",
                obs.timestamp,
                {
                    "step": step,
                    "action_index": action_index,
                    "action_name": action_name,
                    "target_exposure": (
                        action.target_exposure
                        if hasattr(action, "target_exposure")
                        else action
                    ),
                    "position_units_before": prev_units,
                    "account_equity_before": _to_float(info.get("equity")),
                    "diagnostics": getattr(agent, "last_diagnostics", {}),
                },
            )
            obs, reward, terminated, truncated, info = env.step(action)
            if self.capture_account_state:
                account = obs.account
                units = float(account.position_units)
                eq = float(account.equity)
                account_history.append(
                    {
                        "exposure_fraction": (
                            math.copysign(float(account.gross_exposure) / eq, units)
                            if units and eq > 0
                            else 0.0
                        ),
                        "unrealized_pnl": float(account.unrealized_pnl),
                        "balance": float(account.balance),
                    }
                )
            action_index = getattr(agent, "last_action_index", None)
            if action_index is not None:
                action_indices.append(action_index)
                action_diagnostics.append(cast(dict, info["action_diagnostics"]))

            new_equity = _to_float(info["equity"])
            equity.append(new_equity)
            rewards.append(float(reward))
            timestamps.append(np.datetime64(obs.timestamp))
            actions.append(
                float(action_index)
                if action_index is not None
                else float(cast(float, action.target_exposure))
            )
            log_returns.append(math.log(new_equity / equity[-2]) if equity[-2] > 0 else 0.0)
            positions.append(_to_float(info["position_units"]))

            emit(
                "account",
                obs.timestamp,
                {
                    "step": step,
                    "balance": info.get("balance"),
                    "equity": info.get("equity"),
                    "realized_pnl": info.get("realized_pnl"),
                    "unrealized_pnl": info.get("unrealized_pnl"),
                    "free_margin": info.get("free_margin"),
                    "margin_used": info.get("margin_used"),
                    "drawdown": info.get("drawdown"),
                    "position": info.get("position"),
                    "position_units": info.get("position_units"),
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                },
            )

            if _to_float(info.get("units_delta", 0.0)) != 0.0:
                # Account-currency notional of this execution (Phase 3.1).
                account_ccy = str(info.get("account_currency", "USD"))
                quote_ccy = str(info.get("quote_currency", "USD"))
                conversion_rate = _to_float(info.get("trade_conversion_rate", 1.0))
                notional_acct = (
                    _to_float(info["units_delta"]) * _to_float(info["execution_price"])
                    if quote_ccy == account_ccy
                    else abs(_to_float(info["units_delta"]))
                )
                trade_log.append(
                    {
                        "timestamp": str(obs.timestamp),
                        "instrument": spec.instrument,
                        "base_currency": str(info.get("base_currency", "")),
                        "quote_currency": quote_ccy,
                        "account_currency": account_ccy,
                        "old_position": prev_units,
                        "new_position": _to_float(info["position_units"]),
                        "execution_price": (
                            str(info["execution_price"])
                            if info.get("execution_price") is not None
                            else None
                        ),
                        "units_delta": _to_float(info["units_delta"]),
                        "raw_pnl": _to_float(info.get("raw_pnl", 0.0)),
                        "raw_pnl_currency": str(info.get("raw_pnl_currency", quote_ccy)),
                        "converted_pnl": _to_float(info.get("converted_pnl", 0.0)),
                        "conversion_rate": conversion_rate,
                        "notional_account": notional_acct,
                        "cost": _to_float(info.get("trade_cost", 0.0)),
                        "realized_pnl": _to_float(info.get("trade_realized_pnl", 0.0)),
                        "equity_after_trade": new_equity,
                        "step": step,
                    }
                )
                old_position = prev_units
                new_position = _to_float(info["position_units"])
                if bool(info.get("liquidation")):
                    trade_type = "forced_liquidation"
                elif old_position == 0.0:
                    trade_type = "trade_opened"
                elif new_position == 0.0:
                    trade_type = "trade_closed"
                else:
                    trade_type = "trade_adjusted"
                emit(
                    "trade",
                    obs.timestamp,
                    {
                        "step": step,
                        "trade_type": trade_type,
                        "entry_price": info.get("execution_price") if old_position == 0.0 else None,
                        "exit_price": info.get("execution_price") if new_position == 0.0 else None,
                        "execution_price": info.get("execution_price"),
                        "direction": info.get("trade_direction"),
                        "units_delta": info.get("units_delta"),
                        "position_units": info.get("position_units"),
                        "realized_pnl": info.get("trade_realized_pnl", 0.0),
                        "raw_pnl": info.get("raw_pnl", 0.0),
                        "transaction_costs": info.get("trade_cost", 0.0),
                        "conversion_rate": info.get("trade_conversion_rate", 1.0),
                        "account_currency": info.get("account_currency", "USD"),
                        "quote_currency": info.get("quote_currency", "USD"),
                    },
                )
            prev_units = _to_float(info["position_units"])
            if terminated or truncated:
                break

        traj = Trajectory(
            agent_name=agent.name,
            spec=spec,
            timestamps=np.asarray(timestamps, dtype="datetime64[ns]"),
            actions=np.asarray(actions, dtype=np.int64 if action_indices else np.float32),
            rewards=np.asarray(rewards, dtype=np.float64),
            equity=np.asarray(equity, dtype=np.float64),
            log_returns=np.asarray(log_returns, dtype=np.float64),
            position_units=np.asarray(positions, dtype=np.float64),
            trade_log=trade_log,
            info={
                "instrument": spec.instrument,
                "split": spec.split,
                "initial_balance": initial_balance,
                "final_equity": float(equity[-1]),
                "n_steps": len(rewards),
                "action_indices": action_indices,
                "action_diagnostics": action_diagnostics,
                "action_semantics": "categorical_v1" if action_indices else "continuous_exposure",
            },
        )
        periods = self.periods_per_year(spec.split)
        if self.capture_account_state:
            traj.info.update(
                initial_timestamp=initial_timestamp,
                account_history=account_history,
                terminal_equity_includes_unrealized_pnl=True,
                terminal_liquidation_requested=self.env_config.close_at_episode_end,
                terminated=terminated,
                truncated=truncated,
            )
        traj.metrics = compute_metrics(
            equity=traj.equity,
            log_returns=traj.log_returns,
            position_units=traj.position_units,
            trade_log=traj.trade_log,
            initial_balance=initial_balance,
            periods_per_year=periods,
        )
        emit(
            "episode_end",
            obs.timestamp if len(timestamps) else initial_timestamp,
            {
                "steps": len(rewards),
                "terminated": terminated,
                "truncated": truncated,
                "metrics": traj.metrics,
                "final_equity": equity[-1],
                "completed_trades": info.get("completed_trades", 0),
            },
        )
        return traj

    # -- agent-level evaluation -----------------------------------------------

    def run_agent(
        self,
        agent: TradingAgent,
        specs: list[EpisodeSpec],
    ) -> AgentEvaluation:
        """Run one agent over ``specs``; results grouped by instrument."""
        start = time.perf_counter()
        grouped: dict[str, list[Trajectory]] = defaultdict(list)
        total_steps = 0
        for spec in specs:
            traj = self.run_episode(agent, spec)
            grouped[spec.instrument].append(traj)
            total_steps += traj.n_steps
        wall = time.perf_counter() - start
        return AgentEvaluation(
            agent_name=agent.name,
            config=getattr(agent, "config", None),
            trajectories_by_instrument=dict(grouped),
            wall_seconds=wall,
            steps_per_second=total_steps / wall if wall > 0 else 0.0,
        )


def evaluate(
    agent: TradingAgent,
    runner: EvaluationRunner,
    episode_specs: list[EpisodeSpec],
) -> AgentEvaluation:
    """Convenience wrapper matching the Phase-2 spec's ``evaluate(...)``."""
    return runner.run_agent(agent, episode_specs)
