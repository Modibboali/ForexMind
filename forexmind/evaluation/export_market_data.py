"""Export the exact ForexMind M5 bars used by a simulation for MT5 context."""

from __future__ import annotations

import argparse
from pathlib import Path

from forexmind.data.schema import CLOSE, HIGH, LOW, OPEN, TIMESTAMP
from forexmind.training.data import DEFAULT_PROCESSED_DIR
from forexmind.training.dataset_mmap import resolve_dataset


def export_m5(
    instrument: str,
    output: str | Path,
    *,
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    split: str | None = None,
) -> Path:
    dataset, _ = resolve_dataset(processed_dir=processed_dir, instruments=(instrument.upper(),), backend="auto")
    data = dataset.load(instrument.upper())
    frame = data.m5[[TIMESTAMP, OPEN, HIGH, LOW, CLOSE]].copy()
    if split is not None:
        bounds = dataset.split(instrument.upper(), split)
        frame = frame.iloc[bounds.first_index : bounds.last_index + 1]
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ForexMind M5 bars for the MT5 custom-symbol chart.")
    parser.add_argument("--instrument", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--split", choices=["train", "validation", "test"], default=None)
    args = parser.parse_args()
    print(export_m5(args.instrument, args.output, processed_dir=args.processed_dir, split=args.split))


if __name__ == "__main__":
    main()
