"""Lucy 2.0 API adapter — RESERVED SLOT, not part of the local build.

The plan: everything above runs locally on open weights. This engine id is
reserved so that when Morphcast goes online (the hosted, no-GPU version for
people without a graphics card), the hosted build can flip to Decart's
Lucy 2.0 real-time API by adding a key — with zero restructuring, because
it already speaks the TransformEngine interface.

Enable (hosted build only):
    export MORPHCAST_LUCY_API_KEY=...        # from decart.ai
    export MORPHCAST_LUCY_API_URL=...        # optional override

The desktop/local build intentionally does not load this engine: no API
keys, no cloud calls, no per-second billing.
"""

from __future__ import annotations

import os

from ..stages import Frame
from .base import TransformEngine


class LucyAPIEngine(TransformEngine):
    name = "lucy-api"
    kind = "all"
    local = False  # registry flag: excluded from "all local" claims

    def _disabled(self) -> str:
        return (
            "Lucy 2.0 API is a future slot for the hosted no-GPU version of "
            "Morphcast. To enable it in a hosted build set MORPHCAST_LUCY_API_KEY. "
            "The local app never calls APIs by design — pick a local engine instead."
        )

    def load(self) -> None:
        if not os.environ.get("MORPHCAST_LUCY_API_KEY"):
            raise RuntimeError(self._disabled())
        raise NotImplementedError(
            "wire to the Decart streaming API when building the hosted version "
            "(engine interface already matches: transform(frame, prompt, strength))"
        )

    def transform(self, frame: Frame, prompt: str, strength: float = 0.6) -> Frame:
        raise RuntimeError(self._disabled())
