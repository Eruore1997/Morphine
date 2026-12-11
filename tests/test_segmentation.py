"""PersonMatte fallback: the camera preview's guard must never crash or shift.

v1.7 regression history:
* v1.4 — the 9x9 soften step used ``windows.dot(kernel.reshape(-1))`` which
  raised ``shapes (540, 960, 9, 9) and (81,) not aligned`` on EVERY frame when
  the webcam Frame had no matte and mediapipe was not installed. The camera
  preview never showed an image.
* v1.6 — the crash was fixed, but the fallback still painted a synthetic
  head+body ELLIPSE over the real camera feed; users reported "that synthetic
  shape around my display". The fallback is now a FULL-FRAME passthrough
  matte marked ``matte_source="passthrough"`` in ``Frame.meta`` — engines
  keep the camera image intact and no fake shape can ever appear.
"""

import numpy as np

from morphcast.segmentation import MATTE_SOURCE, PersonMatte
from morphcast.stages import Frame


def _frame(w: int = 96, h: int = 54) -> Frame:
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 2] = 255  # solid frame, like a webcam grab
    return Frame(image=img)


def test_fallback_is_full_frame_passthrough():
    m = PersonMatte._fallback(54, 96)
    assert m.shape == (54, 96)
    assert float(m.min()) == 1.0 and float(m.max()) == 1.0


def test_fallback_has_no_synthetic_ellipse():
    # the old ellipse put a "person" at the head position and background at
    # the corner — a fake shape composited over the camera picture
    m = PersonMatte._fallback(270, 480)
    head_y, head_x = int(270 * 0.32), 240
    assert float(m[head_y, head_x]) == float(m[5, 5])   # uniform: no shape


def test_call_returns_passthrough_matte_without_mediapipe():
    pm = PersonMatte(96, 54)
    pm._failed = True                        # simulate mediapipe missing
    out = pm(_frame(), 0)
    assert out.matte is not None and out.matte.shape == (54, 96)
    assert float(out.matte.min()) == 1.0     # full passthrough, no ellipse
    assert out.meta[MATTE_SOURCE] == "passthrough"
    assert np.array_equal(out.image, _frame().image)   # image untouched


def test_call_never_raises_even_if_segmenter_explodes():
    pm = PersonMatte(96, 54)

    def _boom():
        raise RuntimeError("segmenter exploded")

    pm._load = _boom
    out = pm(_frame(), 0)
    assert out.matte is not None and out.matte.shape == (54, 96)
    assert out.meta[MATTE_SOURCE] == "passthrough"


def test_call_falls_back_to_full_matte_when_everything_fails():
    pm = PersonMatte(96, 54)
    pm._load = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    pm._fallback = lambda h, w: (_ for _ in ()).throw(ValueError("nope"))
    out = pm(_frame(), 0)
    assert out.matte is not None
    assert float(out.matte.min()) == 1.0     # the full-matte last resort
