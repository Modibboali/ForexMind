# DreamerV3 integration

ForexMind DreamerV3 is implemented as a separate algorithm under
`forexmind/dreamer/`. PPO and SAC modules are unchanged.

## Observation contract

The existing encoder is used unchanged. The market window is 64 bars by five
causal return features: `open_return`, `high_return`, `low_return`,
`close_return`, and `log_return`. The account branch is, in order,
`position_exposure`, `position_units_normalized`, `entry_distance`,
`unrealized_pnl_normalized`, `realized_pnl_normalized`,
`equity_return_from_initial`, `drawdown_normalized`, `margin_utilization`,
`free_margin_ratio`, and `leverage_used`. Time features are
`hour_sin`, `hour_cos`, `minute_sin`, `minute_cos`, `day_of_week_sin`,
`day_of_week_cos`, `minutes_since_previous_bar_norm`, `is_weekend_gap`, and
the six session indicators. Instrument identity is the existing seven-wide
one-hot vector.

The market branch uses a small 1-D temporal convolution over `[64, 5]`; account
and time use independent MLPs; instrument identity uses a projection. Their
outputs are fused before entering the RSSM. The decoder has independent market,
account, time, and instrument heads and reconstructs the market as `[64, 5]`.
No image CNN, image decoder, transformer, or action mask is used.

## Algorithm and alignment

The integration retains the upstream Tesla-AGI structure: grouped categorical
RSSM with deterministic GRU state, unimix, straight-through sampling,
KL-balancing/free nats, symlog/two-hot reward and value heads, continuation
prediction, imagination, lambda returns, entropy-regularized actor learning,
and an EMA slow critic.

Replay stores complete episodes as `T+1` observations and `T` transitions.
For transition `t`, action/reward are paired with posterior state `t+1`; replay
sampling pads only within one episode and marks padded transitions invalid.

The actor always produces a categorical distribution over exactly ten existing
ForexMind actions (`0..9`) and never receives an action mask.

## Commands

```text
python -m forexmind.dreamer.train_dreamer --config configs/dreamer_smoke.yaml --max-env-steps 128
python -m forexmind.dreamer.evaluate_dreamer --checkpoint runs/dreamer_run/checkpoints/final.pt --config configs/dreamer_smoke.yaml --split validation
```

The smoke configuration is intentionally small and CPU-compatible. Real runs
should increase `dreamer.batch_size`, `sequence_length`, RSSM dimensions, and
the environment-step budget deliberately.

## Training observability and CPU collection

The full training configuration uses `compute.collect_backend: process` and
`compute.num_workers: auto`. Dreamer reserves one CPU core for the learner and
starts one single-threaded episode collector per remaining core. The workers
receive a fresh policy snapshot after each learner round, so recurrent state is
never shared across episodes.

```text
python -m forexmind.dreamer.train_dreamer \
  --config configs/dreamer_train.yaml \
  --run-dir runs/dreamer_train
```

Training prints world-model, reward, continuation, KL, actor, critic, return,
and collection-throughput metrics. It also writes `learning_curve.csv`,
`training_log.jsonl`, `validation_history.json`, and `training_summary.json`.
Validation metrics include mean/median episode return, log return, profitable
episode fraction, win rate, executions, drawdown, and steps per second.
