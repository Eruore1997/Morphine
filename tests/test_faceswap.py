"""CPU face swap + reference focusing — v1.8 behaviour tests.

The warp core is pure OpenCV (no mediapipe needed), so the geometry tests
run everywhere. Everything mediapipe-dependent is tested through its
GRACEFUL paths (no mediapipe in CI → unavailable / passthrough), never by
assuming a face model is present.
"""

from __future__ import annotations

import sys
from unittest import mock

import numpy as np
import pytest

from morphcast.engines.lightweight import LightweightEngine
from morphcast.faceswap import ReferenceFaceSwap, face_bbox, _warp_face
from morphcast.reference import (
    build_palette,
    focus_reference,
    palette_transfer,
)
from morphcast.stages import Frame


def _noise_image(h: int = 240, w: int = 320, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def _synthetic_landmarks(h: int, w: int, seed: int = 3, n: int = 468) -> np.ndarray:
    """Deterministic face-ish point cloud inside an ellipse (no model needed)."""
    rng = np.random.default_rng(seed)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, 0.3)
    rx, ry = w * 0.18, h * 0.22
    cx, cy = w * 0.5, h * 0.45
    pts = np.stack([cx + rx * np.cos(ang) + rng.normal(0, 1.5, n),
                    cy + ry * np.sin(ang) + rng.normal(0, 1.5, n)], axis=1)
    return pts.astype(np.float32)


# ── focus_reference ──────────────────────────────────────────────────────

def test_focus_reference_without_face_centre_crops():
    """No face detectable (noise) → usable centre crop, never a crash."""
    img = _noise_image()
    out = focus_reference(img)
    assert out.ndim == 3
    assert 0 < out.shape[0] <= img.shape[0]
    assert 0 < out.shape[1] <= img.shape[1]


def test_focus_reference_crops_to_detected_face():
    """With a (mocked) face detection the crop centres on the face."""
    img = _noise_image()
    pts = _synthetic_landmarks(img.shape[0], img.shape[1])
    bbox = face_bbox(pts)
    with mock.patch("morphcast.faceswap.detect_face_points", return_value=pts):
        out = focus_reference(img)
    # crop must lie inside the image and cover roughly the face box + margin
    assert out.shape[0] < img.shape[0] or out.shape[1] < img.shape[1]
    fw = bbox[2] - bbox[0]
    assert out.shape[1] >= fw * 0.9
    assert out.shape[0] >= (bbox[3] - bbox[1]) * 0.9


def test_focus_reference_tiny_face_margin_clamps_to_image():
    img = _noise_image()
    pts = np.full((468, 2), np.float32([2.0, 2.0]))  # degenerate corner "face"
    with mock.patch("morphcast.faceswap.detect_face_points", return_value=pts):
        out = focus_reference(img)
    assert out.size > 0


# ── palette ───────────────────────────────────────────────────────────

def test_palette_transfer_strength_zero_is_passthrough():
    person = _noise_image(seed=11)
    ref = _noise_image(seed=12)
    out = palette_transfer(person, ref, strength=0.0)
    assert np.array_equal(out, person)


def test_palette_transfer_accepts_prebuilt_palette():
    """The hot-loop path: prebuilt palette skips per-frame rebuilding."""
    person = _noise_image(seed=21)
    ref = _noise_image(seed=22)
    palette = build_palette(focus_reference(ref))
    out = palette_transfer(person, palette=palette, strength=0.8)
    assert out.shape == person.shape
    assert not np.array_equal(out, person)          # actually recoloured
    again = palette_transfer(person, palette=palette, strength=0.8)
    assert np.array_equal(out, again)               # deterministic


def test_lightweight_engine_caches_palette_on_set_reference():
    eng = LightweightEngine(320, 240)
    ref = _noise_image(seed=31)
    with mock.patch("morphcast.faceswap.detect_face_points", return_value=None):
        eng.set_reference(ref)
    assert eng._palette is not None
    frame = Frame(image=_noise_image(240, 320, seed=32))
    out = eng.transform(frame, "original", 0.9)
    assert out.image.shape == frame.image.shape


# ── warp core (pure cv2, no mediapipe) ───────────────────────────────

def test_warp_face_identity_when_source_equals_target():
    """Same image, same landmarks → the swap is (almost) a no-op."""
    img = _noise_image(240, 320, seed=41)
    pts = _synthetic_landmarks(240, 320)
    out = _warp_face(img, pts, img, pts, strength=1.0)
    assert out.shape == img.shape
    diff = np.abs(out.astype(int) - img.astype(int))
    # Poisson smoothing changes pixels inside the face, but the rest is exact
    outside = ~_face_mask(240, 320, pts)
    assert diff[outside].max() <= 1


def _face_mask(h: int, w: int, pts: np.ndarray) -> np.ndarray:
    import cv2

    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts.astype(np.int32)), 255)
    return mask > 0


def test_warp_face_moves_pixels_between_different_faces():
    """Textured reference face lands on the target face; background stays.

    seamlessClone (Poisson) transfers STRUCTURE while adapting illumination
    to the target — so assert on texture variance, not on brightness.
    """
    rng = np.random.default_rng(1)
    src = rng.normal(180, 35, (240, 320, 3)).clip(0, 255).astype(np.uint8)
    dst = np.full((240, 320, 3), 20, np.uint8)      # flat dark camera frame
    a = _synthetic_landmarks(240, 320, seed=3)
    b = _synthetic_landmarks(240, 320, seed=9)      # same topology, jittered
    out = _warp_face(src, a, dst, b, strength=1.0)
    mask = _face_mask(240, 320, b)
    assert out[mask].std() > 8                      # reference texture landed
    # background untouched — compare pixels CLEARLY outside the hull: the
    # internal mask is built from ROI-clipped, int-rounded points, so a
    # ~1 px ring at the hull boundary may legitimately change
    import cv2

    band = cv2.dilate(mask.astype(np.uint8) * 255, np.ones((5, 5), np.uint8)) > 0
    far_outside = (~mask) & (~band)
    diff = np.abs(out[far_outside].astype(int) - dst[far_outside].astype(int)).max()
    assert diff <= 3   # Poisson rounding at the clone rect ring, void on video


def test_warp_face_strength_zero_returns_original():
    src = _noise_image(seed=51)
    dst = _noise_image(seed=52)
    a = _synthetic_landmarks(240, 320)
    b = _synthetic_landmarks(240, 320, seed=9)
    out = _warp_face(src, a, dst, b, strength=0.0)
    assert np.array_equal(out, dst)


def test_warp_face_degenerate_landmarks_do_not_crash():
    src = _noise_image(240, 320)
    dst = _noise_image(240, 320, seed=5)
    pts = np.zeros((468, 2), np.float32)            # all in one corner
    out = _warp_face(src, pts, dst, pts.copy(), strength=1.0)
    assert out.shape == dst.shape


# ── ReferenceFaceSwap lifecycle ───────────────────────────────────────

def test_faceswap_without_mediapipe_degrades_cleanly():
    """No mediapipe on CI: set_reference → False, swap → None, no crash."""
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "mediapipe" or name.startswith("mediapipe."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    fs = ReferenceFaceSwap(320, 240)
    with mock.patch.object(sys, "modules", {**sys.modules, "mediapipe": None}), \
            mock.patch("builtins.__import__", side_effect=blocked):
        assert fs.available is False
        assert fs.set_reference(_noise_image()) is False
        assert fs.has_reference is False
        assert fs.swap(_noise_image()) is None


def test_faceswap_clear_reference():
    fs = ReferenceFaceSwap(320, 240)
    pts = _synthetic_landmarks(240, 320)
    with mock.patch("morphcast.faceswap.detect_face_points", return_value=pts), \
            mock.patch.object(ReferenceFaceSwap, "_ensure_meshes", return_value=(object(), object())):
        assert fs.set_reference(_noise_image()) is True
        assert fs.has_reference is True
    fs.clear_reference()
    assert fs.has_reference is False
    assert fs.swap(_noise_image()) is None


def test_faceswap_no_face_in_frame_pauses():
    """Reference prepared, but the camera frame has no face → None (pause)."""
    fs = ReferenceFaceSwap(320, 240)
    ref_pts = _synthetic_landmarks(240, 320, seed=3)
    with mock.patch.object(ReferenceFaceSwap, "_ensure_meshes",
                           return_value=(object(), object())), \
            mock.patch("morphcast.faceswap.detect_face_points",
                       side_effect=[ref_pts, None]):
        assert fs.set_reference(_noise_image()) is True
        assert fs.swap(_noise_image(240, 320, seed=6), 1.0) is None


# ── engine integration ───────────────────────────────────────────────

def test_qwen_plate_palette_source_is_focused():
    """Regression guard: the plate render must build its palette from
    focus_reference(plate) — a full-frame palette was the v1.7 'wash'
    bug. torch is unavailable in CI, so assert on the source instead."""
    import inspect

    from morphcast.engines import qwen_edit

    src = inspect.getsource(qwen_edit.QwenEditEngine._start_render)
    assert "focus_reference(plate)" in src
