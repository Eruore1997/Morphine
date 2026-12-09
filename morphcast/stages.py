"""Frame protocol and the pipeline runner.

A Stage is anything callable as ``stage(frame, ctx) -> Frame``. The runner
measures each stage so the HUD / logs always show where time goes — the same
contract the browser demo implements in JavaScript.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np


@dataclass
class Frame:
    """BGR uint8 image plus the person matte (float 0..1, same HxW)."""

    image: np.ndarray
    matte: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]


class Stage(Protocol):
    name: str

    def __call__(self, frame: Frame, ctx: dict[str, Any]) -> Frame: ...


@dataclass
class FnStage:
    """Wrap a plain function (frame, ctx) -> Frame as a named stage."""

    name: str
    fn: Callable[[Frame, dict[str, Any]], Frame]

    def __call__(self, frame: Frame, ctx: dict[str, Any]) -> Frame:
        return self.fn(frame, ctx)


@dataclass
class StageTiming:
    name: str
    ms: float


def _noop(frame: Frame, ctx: dict[str, Any]) -> Frame:
    return frame


class Pipeline:
    """Ordered stages with per-stage timing; the OBS-side loop lives here."""

    def __init__(self) -> None:
        self.stages: list[Stage] = []
        self.timings: dict[str, float] = {}
        self.ctx: dict[str, Any] = {"persona": {}, "queue": []}

    def add(self, stage: Stage) -> "Pipeline":
        self.stages.append(stage)
        return self

    def run(self, frame: Frame) -> tuple[Frame, list[StageTiming]]:
        out = frame
        timings: list[StageTiming] = []
        for stage in self.stages:
            t0 = time.perf_counter()
            out = stage(out, self.ctx)
            ms = (time.perf_counter() - t0) * 1000.0
            self.timings[stage.name] = ms
            timings.append(StageTiming(stage.name, ms))
        return out, timings

    def summary(self) -> str:
        if not self.timings:
            return "no stages run yet"
        total = sum(self.timings.values())
        parts = " · ".join(f"{k} {v:.1f}ms" for k, v in self.timings.items())
        return f"{parts} · total {total:.1f}ms"
