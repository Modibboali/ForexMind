# ForexMind simulation playback in MetaTrader 5

ForexMind remains the simulator.  MT5 only renders the versioned event stream;
it does not send orders, calculate PnL, or replace the ForexMind environment.

## Run a frozen simulation

Use a trained PPO or SAC checkpoint:

```powershell
python -m forexmind.evaluation.simulation `
  --checkpoint runs\ppo_stable_seed1\checkpoints\best.pt `
  --config configs\ppo_stable.yaml `
  --split test `
  --instrument GBPUSD `
  --horizon 320 `
  --seed 42 `
  --events runs\mt5\events.jsonl `
  --control-file runs\mt5\control.txt `
  --speed 1
```

Use `--stochastic` to sample policy actions where supported.  Omit `--speed`
or set it to `0` for an immediate run.  The same event log can be replayed
without loading the checkpoint again.

DreamerV3 checkpoints use the same command and require the Dreamer YAML:

```powershell
python -m forexmind.evaluation.simulation `
  --checkpoint runs\dreamer_run\checkpoints\final.pt `
  --config configs\dreamer_smoke.yaml `
  --instrument EURUSD
```

The runner uses `ForexEnvironment`, `ObservationEncoder`, the existing M1/M5
execution timing, and the existing portfolio/reward implementation.  It never
performs optimizer or gradient updates.  It writes a summary next to the event
file as `events.summary.json`.

## Playback controls

The control file is a plain text file.  Write one command per line while a run
is active:

```text
pause
resume
step
speed=2
stop
```

`speed=2` means two simulation decisions per second.  `step` executes exactly
one decision while paused.  A stop request raises a controlled simulation-stop
exception; it does not alter a checkpoint or broker state.

## Use the MT5 visualizer

1. Copy `forexmind/evaluation/visualization/mql5/ForexMindVisualizer.mq5` to
   the MT5 `MQL5/Experts` directory and compile it in MetaEditor.
2. Attach `ForexMindVisualizer` to the chart for the selected currency pair.
3. Set `EventFile` to the JSONL path relative to MT5's Common Files directory,
   for example `ForexMind\\events.jsonl`.
4. Set `ControlFile` to `ForexMind\\control.txt`.
5. Copy the Python-generated `events.jsonl` into that Common Files directory,
   or configure the output path there before starting the simulation.

The EA draws entries, adjustments, closes, and forced liquidations from the
actual ForexMind execution price in the event stream.  Green and red objects
represent profitable and losing execution events; orange marks forced
liquidation.  The chart comment shows the latest account event.

## Import the exact ForexMind candles

Broker candles may differ from the historical data used by ForexMind.  Export
the exact M5 bars used by the simulation and use them to build an MT5 custom
symbol if candle-level fidelity is required:

```powershell
python -m forexmind.evaluation.export_market_data `
  --instrument GBPUSD `
  --split test `
  --output runs\mt5\GBPUSD_m5.csv
```

The EA never uses chart prices for execution markers; it uses the prices
recorded by ForexMind.  This keeps visualization separate from simulation and
prevents look-ahead or broker-data substitution.
