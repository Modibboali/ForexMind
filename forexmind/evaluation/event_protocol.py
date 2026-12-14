"""Versioned, JSON-safe events emitted by ForexMind simulations.

The protocol is deliberately transport-agnostic.  The default MT5 transport is
JSONL because it is inspectable, replayable, and works without broker APIs or
third-party messaging libraries.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL_NAME = "forexmind.mt5.events"
PROTOCOL_VERSION = 1


def json_safe(value: Any) -> Any:
    """Convert domain/numpy values to deterministic JSON-compatible values."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.datetime64):
        return str(value)
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def make_event(
    event_type: str,
    *,
    sequence: int,
    run_id: str,
    instrument: str,
    timestamp: object,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one protocol event with a stable envelope."""
    return json_safe(
        {
            "protocol": PROTOCOL_NAME,
            "version": PROTOCOL_VERSION,
            "sequence": sequence,
            "run_id": run_id,
            "event_type": event_type,
            "instrument": instrument,
            "timestamp": timestamp,
            "payload": payload or {},
        }
    )


class JsonlEventWriter:
    """Append-only event sink suitable for replay and MT5 consumption."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8", buffering=1)

    def __call__(self, event: dict[str, Any]) -> None:
        self._handle.write(json.dumps(json_safe(event), separators=(",", ":")) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> JsonlEventWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class JsonlEventReader:
    """Read and validate a recorded event stream for offline replay."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __iter__(self):  # type: ignore[no-untyped-def]
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("protocol") != PROTOCOL_NAME:
                    raise ValueError(f"line {line_number}: unsupported event protocol")
                if event.get("version") != PROTOCOL_VERSION:
                    raise ValueError(f"line {line_number}: unsupported event version")
                yield event
