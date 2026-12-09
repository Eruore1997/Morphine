"""Latency calculator for the whole Morphcast pipeline.

Answers, per frame, exactly where the time goes:

  * camera input   — how long ``cap.read()`` blocked and how stale the frame
                     already was when we got it (driver + USB queueing);
  * audio input    — how stale the last mic block is and how much audio is
                     buffered for lip sync;
  * transformed output — every pipeline stage (matte → transform →
                     lip-guard → output) plus the end-to-end frame budget
                     with p50 / p95 / max and the achieved fps.

Used by the GUI (LATENCY panel, updated every second), by the CLI (5-second
console lines, final table, optional CSV) and by tests. Pure stdlib.

Headless smoke test of the monitor itself:
    python -m morphcast --dry-run --frames 120 --latency-csv latency.csv
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Iterator


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile on an already-sorted list (ms values)."""
    if not sorted_values:
        return 0.0
    rank = math.ceil(pct / 100.0 * len(sorted_values))  # nearest-rank definition
    idx = min(len(sorted_values) - 1, max(0, rank - 1))
    return sorted_values[idx]


class _Stat:
    """Rolling statistics for one named probe."""

    def __init__(self, history: int) -> None:
        self._values: deque[float] = deque(maxlen=history)

    def add(self, ms: float) -> None:
        self._values.append(float(ms))

    def as_dict(self) -> dict[str, Any]:
        vals = sorted(self._values)
        n = len(vals)
        return {
            "last": vals[-1] if vals else 0.0,
            "mean": sum(vals) / n if n else 0.0,
            "p50": _percentile(vals, 50),
            "p95": _percentile(vals, 95),
            "max": vals[-1] if vals else 0.0,
            "n": n,
        }

    def __len__(self) -> int:
        return len(self._values)


class LatencyMonitor:
    """Per-frame latency meter for capture → transform → output.

    >>> mon = LatencyMonitor()
    >>> mon.start_frame()
    >>> with mon.stage("transform"):
    ...     pass                      # heavy work
    >>> mon.note_camera_input(read_ms=9.0, age_ms=38.0)
    >>> mon.note_audio_input(age_ms=11.0, buffer_ms=320.0)
    >>> e2e = mon.finish_frame(fps=30.0)
    >>> print(mon.summary_line())     # one live line for the HUD
    """

    #: canonical stage names, in pipeline order (extras are kept too)
    STAGE_ORDER = ("capture", "mic", "matte", "transform", "lip-guard", "output")

    def __init__(self, history: int = 600, max_rows: int = 100_000) -> None:
        self.history = int(history)
        self._stats: dict[str, _Stat] = {}
        self._e2e = _Stat(history)
        self._frame_start: float | None = None
        self._frame_ms: dict[str, float] = {}
        self._input = {"cam_read_ms": 0.0, "cam_age_ms": 0.0,
                       "mic_age_ms": 0.0, "mic_buffer_ms": 0.0}
        self._fps = 0.0
        self._rows: deque[dict[str, float]] = deque(maxlen=max_rows)
        self._started_at = time.time()

    # ── per-frame probes ─────────────────────────────────────────────────
    def start_frame(self) -> None:
        """Mark the start of one frame (call right before grabbing the camera)."""
        self._frame_start = time.perf_counter()
        self._frame_ms = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time one pipeline stage:  ``with mon.stage("transform"): work()."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            self._frame_ms[name] = ms
            self._stat(name).add(ms)

    def note_camera_input(self, read_ms: float, age_ms: float | None = None) -> None:
        """Camera input latency: capture-read duration (+ frame age at hand-off)."""
        self._input["cam_read_ms"] = float(read_ms)
        self._stat("input.camera_read").add(read_ms)
        if age_ms is not None:
            self._input["cam_age_ms"] = float(age_ms)
            self._stat("input.camera_age").add(age_ms)

    def note_audio_input(self, age_ms: float | None = None, buffer_ms: float | None = None) -> None:
        """Audio input latency: staleness of the newest mic block + buffer depth."""
        if age_ms is not None:
            self._input["mic_age_ms"] = float(age_ms)
            self._stat("input.mic_age").add(age_ms)
        if buffer_ms is not None:
            self._input["mic_buffer_ms"] = float(buffer_ms)
            self._stat("input.mic_buffer").add(buffer_ms)

    def finish_frame(self, fps: float | None = None) -> float:
        """Close the frame; returns end-to-end ms (frame start → now)."""
        if self._frame_start is None:
            return 0.0
        e2e = (time.perf_counter() - self._frame_start) * 1000.0
        self._e2e.add(e2e)
        if fps is not None:
            self._fps = float(fps)
        row = {"e2e_ms": e2e, "fps": self._fps, **{k: v for k, v in self._input.items()}}
        row.update({f"stage_{k}": v for k, v in self._frame_ms.items()})
        self._rows.append(row)
        self._frame_start = None
        return e2e

    def _stat(self, name: str) -> _Stat:
        if name not in self._stats:
            self._stats[name] = _Stat(self.history)
        return self._stats[name]

    # ── reads ────────────────────────────────────────────────────────────
    def snapshot(self) -> dict[str, Any]:
        """Full machine-readable snapshot (GUI panel / JSON report)."""
        stages = {name: stat.as_dict() for name, stat in self._stats.items()}
        ordered = {k: stages[k] for k in self.STAGE_ORDER if k in stages}
        ordered.update({k: v for k, v in stages.items() if k not in ordered})
        return {
            "fps": self._fps,
            "stages": ordered,
            "e2e": self._e2e.as_dict(),
            "input": dict(self._input),
            "frames": len(self._e2e),
            "started_at": self._started_at,
            "generated_at": time.time(),
        }

    def summary_line(self) -> str:
        """One compact line for the HUD / status bar."""
        s = self.snapshot()
        parts: list[str] = []
        e2e = s["e2e"]
        if e2e["n"]:
            parts.append(f"E2E {e2e['mean']:.0f}ms (p95 {e2e['p95']:.0f})")
        for name in self.STAGE_ORDER:
            st = s["stages"].get(name)
            if st and st["n"]:
                parts.append(f"{name} {st['mean']:.1f}")
        inp = s["input"]
        if inp["cam_age_ms"] or inp["cam_read_ms"]:
            parts.append(f"cam age {inp['cam_age_ms']:.0f}ms")
        if inp["mic_age_ms"] or inp["mic_buffer_ms"]:
            parts.append(f"mic age {inp['mic_age_ms']:.0f}/buf {inp['mic_buffer_ms']:.0f}ms")
        if s["fps"]:
            parts.append(f"{s['fps']:.1f} fps")
        return " · ".join(parts) if parts else "no frames measured yet"

    def report_text(self) -> str:
        """Aligned human table (CLI final report)."""
        s = self.snapshot()
        lines = ["Morphcast latency report", "─" * 66,
                 f"{'probe':<22}{'last':>8}{'mean':>8}{'p50':>8}{'p95':>8}{'max':>8}{'n':>7}",
                 "─" * 66]
        rows = [("E2E (frame budget)", s["e2e"])]
        for name, st in s["stages"].items():
            rows.append((name, st))
        for name, st in rows:
            lines.append(f"{name:<22}{st['last']:>7.1f}ms{st['mean']:>7.1f}ms"
                         f"{st['p50']:>7.1f}ms{st['p95']:>7.1f}ms{st['max']:>7.1f}ms{st['n']:>7}")
        inp = s["input"]
        lines.append("─" * 66)
        lines.append(f"input · camera read {inp['cam_read_ms']:.1f}ms · frame age {inp['cam_age_ms']:.0f}ms · "
                     f"mic block age {inp['mic_age_ms']:.0f}ms · audio buffered {inp['mic_buffer_ms']:.0f}ms")
        lines.append(f"throughput · {s['fps']:.1f} fps · {s['frames']} frames measured")
        return "\n".join(lines)

    # ── export ───────────────────────────────────────────────────────────
    def write_csv(self, path: str) -> int:
        """Write one row per measured frame; returns the row count."""
        fields = ["n", "e2e_ms", "fps", "cam_read_ms", "cam_age_ms",
                  "mic_age_ms", "mic_buffer_ms"]
        stage_names: list[str] = []
        for row in self._rows:
            for key in row:
                if key.startswith("stage_") and key not in stage_names:
                    stage_names.append(key)
        fields += stage_names
        with open(path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for n, row in enumerate(self._rows, 1):
                writer.writerow({"n": n, **row})
        return len(self._rows)

    def write_json(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.snapshot(), fh, indent=2)
