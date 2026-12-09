"""Transform engine protocol.

An engine turns a Frame into a Frame. Engines never touch capture or
output — the pipeline runner owns ordering, timing and the swap context.

Upgrade path: implement the same three methods against StreamDiffusion,
LTX-Video or a hosted API and register it in engines/__init__.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from ..stages import Frame


class TransformEngine(ABC):
    """One engine per swap kind (character / environment / outfit)."""

    name: str = "base"
    kind: str = "generic"
    #: set True in adapters that actually condition on a reference image
    supports_reference: bool = False

    @abstractmethod
    def load(self) -> None:
        """Download / warm up weights. Called once before the loop starts."""

    @abstractmethod
    def transform(self, frame: Frame, prompt: str, strength: float = 0.6) -> Frame:
        """Apply one persona prompt to the frame, preserving the person matte."""

    def set_reference(self, image_bgr: "np.ndarray | None") -> None:
        """Optional: a reference image ("make me look like this").

        Engines that support conditioning override this; the default stores
        nothing and reports unsupported so the UI can say so.
        """
        self._reference = image_bgr

    def warmup(self, frame: Frame) -> None:
        """Optional: run a dummy frame so the first real frame isn't slow."""
        try:
            self.transform(frame, "warmup", strength=0.0)
        except Exception:  # pragma: no cover - warmup is best-effort
            pass

    def stats(self) -> dict[str, Any]:
        return {"engine": self.name, "kind": self.kind}
