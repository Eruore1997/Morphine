"""PersonMatte fallback: the camera preview's guard must never crash or shift.

Regression for the v1.4 field report — the 9x9 soften step used
``windows.dot(kernel.reshape(-1))`` which raised
``shapes (540, 960, 9, 9) and (81,) not aligned`` on EVERY frame when the
webcam Frame had no matte and mediapipe was not installed. Result: the
camera preview never showed an image.
"""

import numpy as np

from morphcast.segmentation import PersonMatte
from morphcast.stages import Frame


def _frame(w: int = 96, h: int = 54) -> Frame:
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 2] = 255  # solid frame, like a webcam grab
    return Frame(image=img)


def test_fallback_shape_and_range():
    m = PersonMatte._fallback(54, 96)
    assert m.shape == (54, 96)
    assert float(m.min()) >= 0.0 and float(m.max()) <= 1.0


def test_fallback_soften_matches_box_blur():
    # the head ellipse centre survives the 9x9 soften, the far corner does not
    m = PersonMatte._fallback(270, 480)
    head_y, head_x = int(270 * 0.32), 240
    assert float(m[head_y, head_x]) > 0.95   # still person
    assert float(m[5, 5]) < 0.05             # still background


def test_call_returns_usable_matte_without_mediapipe():
    pm = PersonMatte(96, 54)
    pm._failed = True                        # simulate mediapipe missing
    out = pm(_frame(), 0)
    assert out.matte is not None and out.matte.shape == (54, 96)
    assert np.array_equal(out.image, _frame().image)   # image untouched


def test_call_never_raises_even_if_segmenter_explodes():
    pm = PersonMatte(96, 54)

    def _boom():
        raise RuntimeError("segmenter exploded")

    pm._load = _boom
    out = pm(_frame(), 0)
    assert out.matte is not None and out.matte.shape == (54, 96)


def test_call_falls_back_to_full_matte_when_everything_fails():
    pm = PersonMatte(96, 54)
    pm._load = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    pm._fallback = lambda h, w: (_ for _ in ()).throw(ValueError("nope"))
    out = pm(_frame(), 0)
    assert out.matte is not None
    assert float(out.matte.min()) == 1.0     # the full-matte last resort
