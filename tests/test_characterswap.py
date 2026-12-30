"""CPU character swap (outfit transfer) — v1.9.5 behaviour tests.

The garment geometry is pure OpenCV (no mediapipe needed), so the warp
tests run everywhere with synthetic pose landmarks. Everything
mediapipe-dependent is tested through its GRACEFUL paths (no mediapipe in
CI → unavailable / passthrough), never by assuming a pose model is present.
"""

from __future__ import annotations

import sys
from unittest import mock

import cv2
import numpy as np
import pytest

from morphcast.characterswap import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NOSE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    ReferenceCharacterSwap,
    _luma_gain,
    _strip_triangles,
    _warp_triangles,
    garment_segments,
)


def _noise_image(h: int = 240, w: int = 320, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def _synthetic_pose(h: int = 240, w: int = 320) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic standing-person landmarks (33 MediaPipe Pose slots)."""
    pts = np.zeros((33, 2), np.float32)
    vis = np.zeros(33, np.float32)
    cx, cy = w * 0.5, h * 0.46
    sw = w * 0.11                                   # half shoulder width
    placements = {
        NOSE: (cx, cy - h * 0.20),
        LEFT_SHOULDER: (cx - sw, cy - h * 0.10),
        RIGHT_SHOULDER: (cx + sw, cy - h * 0.10),
        LEFT_ELBOW: (cx - sw * 1.3, cy),
        RIGHT_ELBOW: (cx + sw * 1.3, cy),
        LEFT_WRIST: (cx - sw * 1.35, cy + h * 0.10),
        RIGHT_WRIST: (cx + sw * 1.35, cy + h * 0.10),
        LEFT_HIP: (cx - sw * 0.7, cy + h * 0.20),
        RIGHT_HIP: (cx + sw * 0.7, cy + h * 0.20),
    }
    for idx, (x, y) in placements.items():
        pts[idx] = (x, y)
        vis[idx] = 0.95
    return pts, vis


def _live_mask(h: int, w: int, segs: dict) -> np.ndarray:
    """Union of a garment topology's triangles as a boolean mask."""
    mask = np.zeros((h, w), np.uint8)
    for tris in segs.values():
        for tri in tris:
            cv2.fillConvexPoly(mask, np.int32(np.round(tri)), 1)
    return mask > 0


# ── garment topology ─────────────────────────────────────────────────────

def test_garment_segments_builds_torso_and_four_strips():
    pts, vis = _synthetic_pose()
    segs = garment_segments(pts, vis)
    assert set(segs) == {"torso", "l-upper-arm", "l-forearm",
                         "r-upper-arm", "r-forearm"}
    assert len(segs["torso"]) == 3                  # pentagon fan
    for name in ("l-upper-arm", "l-forearm", "r-upper-arm", "r-forearm"):
        assert len(segs[name]) == 2                 # oriented quad


def test_garment_segments_missing_hip_drops_torso_keeps_arms():
    pts, vis = _synthetic_pose()
    vis[LEFT_HIP] = 0.1                             # hips out of sight
    segs = garment_segments(pts, vis)
    assert "torso" not in segs
    assert "l-upper-arm" in segs                    # arms need only their joints


def test_garment_segments_hidden_wrist_drops_only_forearm():
    pts, vis = _synthetic_pose()
    vis[LEFT_WRIST] = 0.0
    segs = garment_segments(pts, vis)
    assert "l-forearm" not in segs
    assert "l-upper-arm" in segs
    assert "r-forearm" in segs


def test_garment_segments_degenerate_landmarks_yield_nothing():
    pts = np.full((33, 2), 4.0, np.float32)         # everything in one corner
    vis = np.ones(33, np.float32)
    assert garment_segments(pts, vis) == {}


def test_strip_triangles_overhang_the_joints():
    a = np.float32([100, 80])
    b = np.float32([100, 160])                      # vertical upper arm
    tris = _strip_triangles(a, b, width=24.0)
    assert len(tris) == 2
    corners = np.concatenate([t for t in tris]).reshape(-1, 2)
    ys = corners[:, 1]
    assert ys.min() < a[1] and ys.max() > b[1]      # sleeve covers both joints
    xs = corners[:, 0]
    assert xs.max() - xs.min() >= 24.0              # garment-width coverage


def test_strip_triangles_rejects_too_short_segment():
    a = np.float32([100, 100])
    assert _strip_triangles(a, a + np.float32([1, 0]), 24.0) == []


# ── warp core (pure cv2) ─────────────────────────────────────────────────

def test_warp_triangles_identity_copies_source_pixels():
    img = _noise_image(240, 320, seed=41)
    pts, vis = _synthetic_pose(240, 320)
    segs = garment_segments(pts, vis)
    canvas = np.zeros(img.shape, np.float32)
    mask = np.zeros(img.shape[:2], np.float32)
    for tris in segs.values():
        _warp_triangles(img, canvas, mask, [(t, t) for t in tris])
    inside = mask > 0.5
    assert inside.any()
    assert np.abs(canvas[inside] - img[inside]).max() == 0   # exact copy


def test_warp_triangles_moves_texture_between_poses():
    rng = np.random.default_rng(3)
    src = rng.normal(180, 35, (240, 320, 3)).clip(0, 255).astype(np.uint8)
    dst = np.full((240, 320, 3), 20, np.uint8)
    ref_pts, ref_vis = _synthetic_pose(240, 320)
    live_pts = ref_pts + np.float32([[15, 8]])      # same topology, shifted
    ref_segs = garment_segments(ref_pts, ref_vis)
    live_segs = garment_segments(live_pts, ref_vis)
    canvas = np.zeros(dst.shape, np.float32)
    mask = np.zeros(dst.shape[:2], np.float32)
    for seg, tris in live_segs.items():
        _warp_triangles(src, canvas, mask, list(zip(ref_segs[seg], tris)))
    inside = mask > 0.5
    assert canvas[inside].std() > 8                 # reference texture landed
    # the polygon is closed — everything outside the coverage is untouched
    assert np.abs(canvas[~inside]).max() == 0


# ── lighting adaptation ──────────────────────────────────────────────────

def test_luma_gain_is_clamped():
    dark = np.zeros((10, 10), np.float32) + 10.0
    bright = np.zeros((10, 10), np.float32) + 240.0
    assert _luma_gain(bright, dark) == pytest.approx(0.75)   # garment stays dark
    assert _luma_gain(dark, bright) == pytest.approx(1.25)
    same = np.full((4, 4), 128.0, np.float32)
    assert _luma_gain(same, same) == pytest.approx(1.0)


# ── ReferenceCharacterSwap lifecycle ─────────────────────────────────────

def _armed_charswap(img):
    """Instance with a reference prepared via mocked pose detection."""
    pts, vis = _synthetic_pose(img.shape[0], img.shape[1])
    cs = ReferenceCharacterSwap()
    with mock.patch.object(ReferenceCharacterSwap, "_ensure_poses",
                           return_value=(object(), object())), \
            mock.patch("morphcast.characterswap.detect_pose_points",
                       side_effect=[(pts, vis)]):
        assert cs.set_reference(img) is True
    assert cs.has_reference is True
    return cs, pts, vis


def test_set_reference_without_torso_returns_false():
    img = _noise_image()
    pts, vis = _synthetic_pose(img.shape[0], img.shape[1])
    vis[RIGHT_HIP] = 0.2                            # hips not visible
    cs = ReferenceCharacterSwap()
    with mock.patch.object(ReferenceCharacterSwap, "_ensure_poses",
                           return_value=(object(), object())), \
            mock.patch("morphcast.characterswap.detect_pose_points",
                       return_value=(pts, vis)):
        assert cs.set_reference(img) is False
    assert cs.has_reference is False


def test_swap_identity_when_reference_equals_frame():
    img = _noise_image(240, 320, seed=61)
    cs, pts, vis = _armed_charswap(img)
    with mock.patch.object(ReferenceCharacterSwap, "_ensure_poses",
                           return_value=(object(), object())), \
            mock.patch("morphcast.characterswap.detect_pose_points",
                       return_value=(pts, vis)):
        out = cs.swap(img, None, 1.0)
    assert out is not None and out.shape == img.shape
    segs = garment_segments(pts, vis)
    cover = _live_mask(*img.shape[:2], segs)
    band = cv2.dilate(cover.astype(np.uint8) * 255,
                      np.ones((51, 51), np.uint8)) > 0
    # identical image + identical landmarks = identity warp: outside the
    # feathered garment ring the frame is byte-exact
    assert np.array_equal(out[~band], img[~band])


def test_swap_transfers_reference_garment_texture():
    ref = _noise_image(240, 320, seed=71)
    live = np.full((240, 320, 3), 30, np.uint8)
    cs, pts, vis = _armed_charswap(ref)
    with mock.patch.object(ReferenceCharacterSwap, "_ensure_poses",
                           return_value=(object(), object())), \
            mock.patch("morphcast.characterswap.detect_pose_points",
                       return_value=(pts, vis)):
        out = cs.swap(live, None, 1.0)
    assert out is not None
    segs = garment_segments(pts, vis)
    cover = _live_mask(*live.shape[:2], segs)
    assert out[cover].std() > 8                     # the photo's clothes landed
    band = cv2.dilate(cover.astype(np.uint8) * 255,
                      np.ones((51, 51), np.uint8)) > 0
    diff = np.abs(out[~band].astype(int) - live[~band].astype(int)).max()
    assert diff == 0                                # room outside stays live


def test_swap_gates_paint_through_person_matte():
    ref = _noise_image(240, 320, seed=81)
    live = np.full((240, 320, 3), 30, np.uint8)
    cs, pts, vis = _armed_charswap(ref)
    matte = np.zeros((240, 320), np.float32)        # "no person detected"
    with mock.patch.object(ReferenceCharacterSwap, "_ensure_poses",
                           return_value=(object(), object())), \
            mock.patch("morphcast.characterswap.detect_pose_points",
                       return_value=(pts, vis)):
        out = cs.swap(live, matte, 1.0)
    assert out is not None
    assert np.array_equal(out, live)                # matte 0 → nothing painted


def test_swap_without_pose_in_frame_pauses():
    img = _noise_image(240, 320)
    cs, _pts, _vis = _armed_charswap(img)
    with mock.patch.object(ReferenceCharacterSwap, "_ensure_poses",
                           return_value=(object(), object())), \
            mock.patch("morphcast.characterswap.detect_pose_points",
                       side_effect=[None]):
        assert cs.swap(img, None, 1.0) is None


def test_swap_strength_zero_is_a_pause():
    img = _noise_image(240, 320)
    cs, pts, vis = _armed_charswap(img)
    with mock.patch.object(ReferenceCharacterSwap, "_ensure_poses",
                           return_value=(object(), object())), \
            mock.patch("morphcast.characterswap.detect_pose_points",
                       return_value=(pts, vis)):
        assert cs.swap(img, None, 0.0) is None


def test_swap_live_torso_out_of_frame_pauses():
    """Live body visible but hips hidden → torso cannot be built → None."""
    img = _noise_image(240, 320)
    cs, pts, vis = _armed_charswap(img)
    live_vis = vis.copy()
    live_vis[LEFT_HIP] = 0.1
    live_vis[RIGHT_HIP] = 0.1
    with mock.patch.object(ReferenceCharacterSwap, "_ensure_poses",
                           return_value=(object(), object())), \
            mock.patch("morphcast.characterswap.detect_pose_points",
                       return_value=(pts, live_vis)):
        assert cs.swap(img, None, 1.0) is None


def test_clear_reference_resets_state():
    img = _noise_image(240, 320)
    cs, _pts, _vis = _armed_charswap(img)
    cs.clear_reference()
    assert cs.has_reference is False
    assert cs.swap(img, None, 1.0) is None


def test_charswap_without_mediapipe_degrades_cleanly():
    """No mediapipe on CI: available False, set_reference False, no crash."""
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "mediapipe" or name.startswith("mediapipe."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    cs = ReferenceCharacterSwap()
    with mock.patch.object(sys, "modules", {**sys.modules, "mediapipe": None}), \
            mock.patch("builtins.__import__", side_effect=blocked):
        assert cs.available is False
        assert cs.set_reference(_noise_image()) is False
        assert cs.has_reference is False
        assert cs.swap(_noise_image()) is None


# ── Worker wiring (source-level guard, mirrors the qwen plate test) ──────

def test_worker_runs_the_outfit_stage_between_face_swap_and_engine():
    import inspect

    from morphcast import gui

    tick = inspect.getsource(gui.Worker._tick)
    assert 'monitor.stage("outfit")' in tick
    assert tick.index("monitor.stage(\"outfit\")") > tick.index('monitor.stage("faceswap")')
    assert tick.index('monitor.stage("outfit")') < tick.index('monitor.stage("transform")')
    assert "outfit swap LIVE" in tick
    ref_src = inspect.getsource(gui.Worker.on_reference)
    assert "self.charswap.set_reference(ref)" in ref_src
    init_src = inspect.getsource(gui.Worker.__init__)
    assert "ReferenceCharacterSwap()" in init_src
