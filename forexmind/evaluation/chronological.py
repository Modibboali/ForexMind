"""Continuous single-account validation paths, evaluated per instrument.

Each instrument is a legitimate chronological strategy path. Multiple
instruments are intentionally not averaged into a fictional portfolio.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from torch import nn

from forexmind.config import EnvironmentConfig
from forexmind.data.splits import SplitDataset
from forexmind.episodes.sampler import EpisodeSpec
from forexmind.episodes.trajectory import Trajectory
from forexmind.evaluation.metrics import compute_series_metrics
from forexmind.evaluation.metrics import trade_statistics
from forexmind.evaluation.runner import EvaluationRunner
from forexmind.evaluation.sampled import action_summary
from forexmind.observation.encoder import ObservationEncoder
from forexmind.observation.window import WindowConfig
from forexmind.training.policies import PolicyAgent


def chronological_spec(
    dataset: SplitDataset,
    instrument: str,
    split: str,
    context_length: int,
    seed: int,
    horizon: int | None = None,
) -> EpisodeSpec:
    """Cover a chronological window with one persistent account lifecycle."""
    bounds = dataset.split(instrument, split)
    start = bounds.first_index + context_length
    available = bounds.last_index - start
    if available < 1:
        raise ValueError(f"insufficient chronological data for {instrument}/{split}")
    if horizon is None:
        horizon = available
    if horizon < 1 or horizon > available:
        raise ValueError(
            f"chronological horizon must be in [1, {available}] for {instrument}/{split}"
        )
    return EpisodeSpec(
        instrument=instrument,
        split=split,
        start_index=start,
        end_index=start + horizon,
        horizon=horizon,
        context_length=context_length,
        seed=seed,
    )


def chronological_periods_per_year(trajectory: Trajectory) -> float:
    """Annualization from decisions divided by the path's elapsed calendar time."""
    initial = np.datetime64(str(trajectory.info["initial_timestamp"]), "ns")
    final = trajectory.timestamps[-1]
    span_seconds = float((final - initial) / np.timedelta64(1, "s"))
    if span_seconds <= 0:
        raise ValueError("chronological path has non-positive elapsed time")
    years = span_seconds / (365.25 * 24 * 3600)
    return trajectory.n_steps / years


def continuous_evaluation_config(env_config: EnvironmentConfig) -> EnvironmentConfig:
    """Return an evaluation-only config for one persistent account path.

    Training deliberately uses one-trade terminal rewards.  Chronological
    evaluation instead keeps the account alive after a voluntary close so the
    policy can complete multiple trades over the same market path.  The
    horizon still ends the path and forces liquidation when necessary.
    """
    return replace(
        env_config,
        reward=replace(env_config.reward, episodic_trade_reward_enabled=False),
        close_at_episode_end=True,
    )


def _closed_trade_pnls(trajectory: Trajectory) -> list[float]:
    """Extract net PnL values from position-closing executions."""
    closed: list[float] = []
    for entry in trajectory.trade_log:
        old_units = float(entry.get("old_position", 0.0))
        new_units = float(entry.get("new_position", 0.0))
        if abs(old_units) > 1e-12 and abs(new_units) <= 1e-12:
            closed.append(float(entry.get("realized_pnl", 0.0)))
    return closed


def chronological_instrument_report(trajectory: Trajectory) -> dict[str, Any]:
    """Validate and summarize one real continuous account path."""
    if trajectory.n_steps != trajectory.spec.horizon:
        raise ValueError("chronological path ended before its requested horizon")
    if len(trajectory.timestamps) != trajectory.n_steps:
        raise ValueError("chronological timestamp and decision counts differ")
    diffs = np.diff(trajectory.timestamps)
    if np.isnat(trajectory.timestamps).any() or np.any(diffs <= np.timedelta64(0, "ns")):
        raise ValueError("chronological timestamps must be unique and strictly increasing")
    ppy = chronological_periods_per_year(trajectory)
    metrics = compute_series_metrics(trajectory.log_returns, ppy)
    actions = action_summary([trajectory])
    turnover = actions.pop("turnover")
    trading = trade_statistics(
        trajectory.trade_log,
        trajectory.position_units,
        initial_balance=float(trajectory.info["initial_balance"]),
        final_equity=float(trajectory.equity[-1]),
        n_steps=trajectory.n_steps,
    ).to_dict()
    # Strict JSON reports cannot represent ``inf``.  Profit factor is
    # mathematically infinite when there are wins but no losses; expose that
    # as null while retaining the winning/loss counts below.
    if not np.isfinite(float(trading["profit_factor"])):
        trading["profit_factor"] = None
    closed_pnls = _closed_trade_pnls(trajectory)
    winning_trades = sum(pnl > 0.0 for pnl in closed_pnls)
    losing_trades = sum(pnl < 0.0 for pnl in closed_pnls)
    breakeven_trades = sum(pnl == 0.0 for pnl in closed_pnls)
    decisive_trades = winning_trades + losing_trades
    account_history = trajectory.info.get("account_history", [])
    terminal = account_history[-1] if account_history else {}
    return {
        "evaluation_type": "chronological",
        "is_portfolio_path": True,
        "account_lifecycle_count": 1,
        "continuous_trading": True,
        "episodic_trade_reward_enabled": False,
        "instrument": trajectory.spec.instrument,
        "split": trajectory.spec.split,
        "start_timestamp": trajectory.info["initial_timestamp"],
        "end_timestamp": str(trajectory.timestamps[-1]),
        "initial_balance": float(trajectory.info["initial_balance"]),
        "final_balance": terminal.get("balance"),
        "final_equity": float(trajectory.equity[-1]),
        "final_position_units": float(trajectory.position_units[-1]),
        "timestamps_strictly_increasing": True,
        "duplicate_timestamp_count": 0,
        "overlapping_period_count": 0,
        "periods_per_year": ppy,
        **metrics,
        "portfolio_sharpe": metrics["sharpe"],
        "portfolio_sortino": metrics["sortino"],
        "portfolio_calmar": metrics["calmar"],
        "turnover": turnover,
        "actual_executions": actions["actual_executions"],
        "position_changes": actions["position_changes"],
        "sign_reversals": actions["sign_reversals"],
        "trading": trading,
        "closed_trades": len(closed_pnls),
        "winning_trades": winning_trades,
        "losing_trades": losing_trades,
        "breakeven_trades": breakeven_trades,
        "win_rate": winning_trades / decisive_trades if decisive_trades else 0.0,
        "actions": actions,
        "terminal_equity_includes_unrealized_pnl": True,
        "terminal_liquidation_requested": trajectory.info[
            "terminal_liquidation_requested"
        ],
    }


class ChronologicalEvaluator:
    """Run one continuous validation account per instrument."""

    def __init__(
        self,
        dataset: SplitDataset,
        env_config: EnvironmentConfig,
        encoder: ObservationEncoder,
        window_config: WindowConfig,
    ) -> None:
        self.dataset = dataset
        # This override is intentionally local to evaluation. Training keeps
        # the checkpoint's single-trade episodic reward configuration.
        continuous_config = continuous_evaluation_config(env_config)
        self.runner = EvaluationRunner(
            dataset,
            continuous_config,
            encoder,
            window_config,
            capture_account_state=True,
        )
        self.context_length = window_config.context_length

    def evaluate(
        self,
        policy: nn.Module,
        algorithm: str,
        *,
        split: str = "validation",
        instruments: tuple[str, ...] | list[str] | None = None,
        seed: int = 42,
        steps: int | None = None,
    ) -> dict[str, Any]:
        selected = list(instruments or self.dataset.instruments)
        reports: dict[str, dict[str, Any]] = {}
        for offset, instrument in enumerate(selected):
            spec = chronological_spec(
                self.dataset,
                instrument,
                split,
                self.context_length,
                seed + offset,
                horizon=steps,
            )
            agent = PolicyAgent(policy, algorithm, name=f"{algorithm}_chronological")
            trajectory = self.runner.run_episode(agent, spec)
            reports[instrument] = chronological_instrument_report(trajectory)
        return {
            "evaluation_type": "chronological_per_instrument",
            "is_portfolio_path": False,
            "combined_portfolio_metrics": None,
            "combined_portfolio_metrics_unavailable_reason": (
                "Independent instrument accounts are not a multi-instrument portfolio"
            ),
            "split": split,
            "seed": seed,
            "per_instrument": reports,
        }
