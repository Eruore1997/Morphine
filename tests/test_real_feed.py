"""The core product guarantee: the display shows the REAL camera picture.

v1.7 field report: "still carried that synthetic shape around my display"
(the old synthetic-ellipse fallback matte drove procedural background + rim
light compositing over the webcam image) and "when I chose my external
webcam it went blank" (black frames were yielded as valid forever).

These tests pin the fixed behaviour:
* with no segmentation available → engine output IS the camera image for the
  "original" look (passthrough), never a composited synthetic scene;
* with a REAL matte (synthetic demo frames carry one) → background swap
  still works as designed;
* the lip guard does not paste garbage when the matte is a passthrough;
* black frames are detected, never yielded.
"""

import numpy as np

from morphcast.engines.lightweight import LightweightEngine
from morphcast.lipsync import LipSyncGuard
from morphcast.segmentation import MATTE_SOURCE, PersonMatte
from morphcast.stages import Frame


def _camera_frame(w: int = 96, h: int = 54) -> Frame:
    rng = np.random.default_rng(7)
    img = rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)
    return Frame(image=img)


def _passthrough_frame(w: int = 96, h: int = 54) -> Frame:
    frame = _camera_frame(w, h)
    pm = PersonMatte(w, h)
    pm._failed = True                       # no mediapipe, no model
    return pm(frame, 0)


def test_original_look_is_the_camera_itself_when_no_segmentation():
    eng = LightweightEngine(96, 54)
    frame = _passthrough_frame()
    out = eng.transform(frame, "original", 0.55)
    assert out.meta.get("background") == "off"
    assert np.array_equal(out.image, frame.image)   # byte-identical camera picture


def test_stylised_look_grades_whole_frame_without_synthetic_shape():
    eng = LightweightEngine(96, 54)
    frame = _passthrough_frame()
    out = eng.transform(frame, "neon-ronin", 0.55)
    assert out.meta.get("background") == "off"
    # the grade applies, but nothing was replaced by a procedural scene
    assert not np.array_equal(out.image, frame.image)
    assert out.image.shape == frame.image.shape


def test_real_matte_still_gets_background_swap():
    # synthetic demo frames carry a real matte — scenes must keep working
    from morphcast.capture import SyntheticSource

    src = SyntheticSource(96, 54, 30)
    frame = next(src.frames())
    assert frame.matte is not None
    assert float(frame.matte.min()) == 0.0           # has background pixels

    eng = LightweightEngine(96, 54)
    out = eng.transform(frame, "original", 0.55)
    assert out.meta.get("background") == "studio"
    assert not np.array_equal(out.image, frame.image)


def test_lip_guard_ignores_passthrough_matte():
    guard = LipSyncGuard(96, 54, enabled=True)
    transformed = _passthrough_frame()               # any Frame works here
    original = _passthrough_frame()
    out = guard.process(transformed, original)
    # FaceMesh missing + matte=None → no regions → output untouched
    assert np.array_equal(out.image, transformed.image)


def test_webcam_black_frame_detector():
    from morphcast.capture import WebcamSource

    black = np.zeros((54, 96, 3), np.uint8)
    dark_room = np.full((54, 96, 3), 24, np.uint8)   # sensor noise floor
    normal = np.full((54, 96, 3), 40, np.uint8)
    assert WebcamSource._is_black(black)
    assert not WebcamSource._is_black(dark_room)     # a dark room is not "dead"
    assert not WebcamSource._is_black(normal)


# ── reference-image conditioning ─────────────────────────────────────────
# v1.7.1 field report: "why don't it swap character with my reference image" —
# the reference was gated behind prompt != "original", so with the default
# look a freshly picked reference changed NOTHING. These tests pin: the
# reference applies on every look (including Original), and the Strength
# slider actually controls it (0 = untouched camera picture).


def _reference_image() -> np.ndarray:
    # strongly saturated red reference — its palette must visibly recolour
    return np.full((54, 96, 3), (30, 30, 210), np.uint8)   # BGR red


def test_reference_applies_on_every_look_including_original():
    eng = LightweightEngine(96, 54)
    eng.set_reference(_reference_image())
    frame = _passthrough_frame()
    out = eng.transform(frame, "original", 0.9)
    assert not np.array_equal(out.image, frame.image)   # reference took effect


def test_reference_strength_zero_leaves_picture_untouched():
    eng = LightweightEngine(96, 54)
    eng.set_reference(_reference_image())
    frame = _passthrough_frame()
    out = eng.transform(frame, "original", 0.0)
    assert np.array_equal(out.image, frame.image)       # slider 0 = no recolour


def test_no_reference_keeps_original_byte_identical():
    eng = LightweightEngine(96, 54)
    frame = _passthrough_frame()
    out = eng.transform(frame, "original", 0.9)
    assert np.array_equal(out.image, frame.image)       # unpicked reference = off
