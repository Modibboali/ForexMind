"""Local file bridge and playback controls for the MT5 visualizer.

The bridge is intentionally one-way for market/trade events.  MT5 can write a
small command file (pause/resume/step/stop/speed=N), while ForexMind remains
the only component that advances the simulation or calculates account state.
"""

from __future__ import annotations

import time
from pathlib import Path


class SimulationStopped(RuntimeError):
    """Raised when the operator asks the simulation to stop."""


class PlaybackController:
    """Poll a human-readable command file between simulation decisions."""

    def __init__(self, control_path: str | Path | None = None, *, steps_per_second: float = 0.0) -> None:
        self.control_path = Path(control_path) if control_path else None
        self.steps_per_second = max(0.0, float(steps_per_second))
        self.paused = False
        self._single_step = False

    def _read_commands(self) -> list[str]:
        if self.control_path is None or not self.control_path.exists():
            return []
        try:
            commands = [line.strip().lower() for line in self.control_path.read_text(encoding="utf-8").splitlines()]
            self.control_path.write_text("", encoding="utf-8")
            return [command for command in commands if command]
        except OSError:
            return []

    def _apply_commands(self) -> None:
        for command in self._read_commands():
            if command == "pause":
                self.paused = True
            elif command in {"resume", "start"}:
                self.paused = False
                self._single_step = False
            elif command == "step":
                self.paused = True
                self._single_step = True
            elif command == "stop":
                raise SimulationStopped("playback stopped by operator")
            elif command.startswith("speed="):
                try:
                    self.steps_per_second = max(0.0, float(command.split("=", 1)[1]))
                except ValueError:
                    pass

    def before_step(self) -> None:
        """Wait until the next decision is allowed to execute."""
        while True:
            self._apply_commands()
            if not self.paused or self._single_step:
                break
            time.sleep(0.1)
        if self._single_step:
            self._single_step = False
        if self.steps_per_second > 0:
            time.sleep(1.0 / self.steps_per_second)


class MT5FileBridge:
    """Bundle the JSONL event writer and optional playback controller."""

    def __init__(
        self,
        event_path: str | Path,
        *,
        control_path: str | Path | None = None,
        steps_per_second: float = 0.0,
    ) -> None:
        from forexmind.evaluation.event_protocol import JsonlEventWriter

        self.writer = JsonlEventWriter(event_path)
        self.playback = PlaybackController(control_path, steps_per_second=steps_per_second)

    def __call__(self, event: dict[str, object]) -> None:
        self.writer(event)

    def close(self) -> None:
        self.writer.close()

    def __enter__(self) -> MT5FileBridge:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
