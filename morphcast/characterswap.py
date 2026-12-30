"""CPU character swap — the outfit half of "make me look like THIS".

faceswap.py puts the reference person's FACE on you. This module dresses you
in their OUTFIT — the garment region of the reference photo warped onto your
body every frame — so picking a reference photo produces a real character
swap (their face + their clothes) with zero GPU and zero model downloads:

1. MediaPipe Pose (33 body landmarks — the model ships inside the mediapipe
   wheel, fully offline, the same package the face swap already uses) finds
   the reference person's shoulders / elbows / wrists / hips once, and your
   body in every camera frame.
2. OpenCV piecewise-affine warps the reference's garment onto the live body:
   a torso pentagon (neck → shoulders → hips) plus four sleeve strips (upper
   arm and forearm, both sides) — all built from pose keypoints, so the
   outfit follows your pose instead of being a static overlay.
3. Blend: feathered mask, gentle luma adaptation (the borrowed garment keeps
   its colours but adopts your brightness), and the person matte gates the
   paint so the room stays live.

Graceful degradation everywhere, mirroring faceswap.py: no mediapipe →
unavailable (status says so); no pose in the reference → ``set_reference``
returns False; shoulders/hips not visible in the live frame → ``swap``
returns None and the pipeline keeps flowing ("step back so your shoulders
and hips are in frame"). Arms swap only when the needed joints are visible
in BOTH the reference and the live frame — a half-visible arm degrades to
torso-only, never to garbage.

Dependencies: opencv-python (core) + mediapipe (already required for the
face swap and the matte) — nothing new to install.
"""

from __future__ import annotations

import threading

import numpy as np

try:
    import cv2
    _CV2 = True
except Exception:  # noqa: BLE001 — opencv is a core dep, but never crash for it
    cv2 = None            # type: ignore[assignment]
    _CV2 = False


# ── MediaPipe Pose landmark indices (the subset this module needs) ────────
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

#: shoulders + hips — the minimum skeleton a torso swap needs
TORSO_JOINTS = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)

#: per-joint visibility floor for a usable landmark
MIN_VISIBILITY = 0.5

#: garment polygons expand past the skeleton by this factor (clothes are
#: wider than bones — the quad must reach the fabric's edge)
GARMENT_EXPAND = 1.28

#: sleeve width as a fraction of shoulder width
UPPER_ARM_WIDTH = 0.34
FOREARM_WIDTH = 0.28
#: sleeves extend this far past the joint (as a fraction of their width)
SLEEVE_OVERHANG = 0.35


def _make_pose(static: bool):
    """Pose instance. The landmark model is bundled in the wheel."""
    import mediapipe as mp

    return mp.solutions.pose.Pose(
        static_image_mode=static,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def detect_pose_points(image_bgr: np.ndarray, pose=None):
    """(33, 2) pixel coords + (33,) visibility for the body in frame, or None.

    Same contract as faceswap.detect_face_points: one-shot when ``pose`` is
    None (own instance, closed after), reusable when the caller passes one.
    Never raises — a missing/broken mediapipe is a None, not a crash.
    """
    own = False
    try:
        own = pose is None
        if own:
            pose = _make_pose(static=True)
        rgb = np.ascontiguousarray(image_bgr[..., ::-1])
        result = pose.process(rgb)
        if not result.pose_landmarks:
            return None
        h, w = image_bgr.shape[:2]
        lm = result.pose_landmarks.landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
        vis = np.array([float(getattr(p, "visibility", 1.0)) for p in lm],
                       dtype=np.float32)
        return pts, vis
    except Exception:  # noqa: BLE001 — detection must never raise into the loop
        return None
    finally:
        if pose is not None and own:
            try:
                pose.close()
            except Exception:  # noqa: BLE001
                pass


# ── garment topology (pure geometry — unit-testable without mediapipe) ────

def _unit_perp(vec: np.ndarray) -> np.ndarray:
    """Unit perpendicular of a 2-vector (falls back to +x when degenerate)."""
    n = float(np.hypot(vec[0], vec[1]))
    if n < 1e-6:
        return np.float32([1.0, 0.0])
    return np.float32([-vec[1] / n, vec[0] / n])


def _torso_triangles(pts: np.ndarray, vis: np.ndarray) -> list:
    """Torso pentagon fan: neck → shoulders → hips → shoulders, 3 triangles.

    The pentagon is expanded past the skeleton (GARMENT_EXPAND) so the warp
    covers fabric, not just the bone quad. Requires all four torso joints.
    """
    for j in TORSO_JOINTS:
        if vis[j] < MIN_VISIBILITY:
            return []
    ls, rs = pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER]
    lh, rh = pts[LEFT_HIP], pts[RIGHT_HIP]
    ms, mh = (ls + rs) / 2.0, (lh + rh) / 2.0
    torso_len = float(np.hypot(*(mh - ms)))
    if torso_len < 8.0:                      # shoulders and hips coincide → junk
        return []
    neck = ms + (pts[NOSE] - ms) * 0.18      # garment top edge at the neck base
    c = (ms + mh) / 2.0
    exp = lambda p: c + (p - c) * GARMENT_EXPAND          # noqa: E731
    poly = [neck, exp(rs), exp(rh), exp(lh), exp(ls)]
    return [(poly[0], poly[1], poly[2]), (poly[0], poly[2], poly[3]),
            (poly[0], poly[3], poly[4])]


def _strip_triangles(a: np.ndarray, b: np.ndarray, width: float) -> list:
    """Two triangles covering an oriented sleeve quad from joint a → b.

    The quad is ``width`` wide around the a→b axis and overhangs both joints,
    so the sleeve covers the elbow / wrist instead of stopping at the bone.
    """
    d = b - a
    n = float(np.hypot(d[0], d[1]))
    if n < 8.0:
        return []
    perp = _unit_perp(d)
    direction = d / n
    over = width * SLEEVE_OVERHANG
    a0, b0 = a - direction * over, b + direction * over
    a1, b1 = a0 + perp * width, b0 + perp * width
    a2, b2 = a0 - perp * width, b0 - perp * width
    return [(a1, b1, b2), (a1, b2, a2)]


def garment_segments(pts: np.ndarray, vis: np.ndarray) -> dict[str, list]:
    """Garment regions from pose landmarks: {segment: [(3,2) triangles]}.

    Deterministic construction order per segment, so the SAME function on
    the reference and on the live frame produces index-matched triangles —
    zipping the two lists pairs source and destination corners exactly.
    """
    segs: dict[str, list] = {}
    torso = _torso_triangles(pts, vis)
    if torso:
        segs["torso"] = torso

    shoulder_w = float(np.hypot(*(pts[RIGHT_SHOULDER] - pts[LEFT_SHOULDER])))
    if shoulder_w < 8.0:
        return segs

    def arm(prefix: str, shoulder: int, elbow: int, wrist: int) -> None:
        if vis[shoulder] >= MIN_VISIBILITY and vis[elbow] >= MIN_VISIBILITY:
            upper = _strip_triangles(pts[shoulder], pts[elbow],
                                     shoulder_w * UPPER_ARM_WIDTH)
            if upper:
                segs[f"{prefix}-upper-arm"] = upper
        if vis[elbow] >= MIN_VISIBILITY and vis[wrist] >= MIN_VISIBILITY:
            fore = _strip_triangles(pts[elbow], pts[wrist],
                                    shoulder_w * FOREARM_WIDTH)
            if fore:
                segs[f"{prefix}-forearm"] = fore

    arm("l", LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
    arm("r", RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
    return segs


def _warp_triangles(src: np.ndarray, canvas: np.ndarray, mask: np.ndarray,
                    pairs: list) -> None:
    """Piecewise-affine warp: for each (src_tri, dst_tri) pair, copy the
    source triangle's pixels onto the destination triangle.

    ``canvas`` (HxWx3 float32) accumulates warped pixels, ``mask`` (HxW
    float32 0..1) accumulates coverage. Same building block as the face
    swap, scaled to the whole garment.
    """
    h, w = mask.shape[:2]
    for s_tri, d_tri in pairs:
        s_tri = np.float32(s_tri)
        d_tri = np.float32(d_tri)
        r1 = cv2.boundingRect(s_tri)
        r2 = cv2.boundingRect(d_tri)
        if r1[2] == 0 or r1[3] == 0 or r2[2] == 0 or r2[3] == 0:
            continue
        s_off = np.float32([r1[0], r1[1]])
        d_off = np.float32([r2[0], r2[1]])
        s_crop = src[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
        mat = cv2.getAffineTransform(s_tri - s_off, d_tri - d_off)
        warped = cv2.warpAffine(s_crop, mat, (r2[2], r2[3]),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT101)
        sub = np.zeros((r2[3], r2[2]), dtype=np.float32)
        cv2.fillConvexPoly(sub, np.int32(np.round(d_tri - d_off)), 1.0)
        dr2 = (slice(r2[1], r2[1] + r2[3]), slice(r2[0], r2[0] + r2[2]))
        m3 = sub[..., None]
        region = canvas[dr2]
        canvas[dr2] = region * (1 - m3) + warped.astype(np.float32) * m3
        mask[dr2] = np.maximum(mask[dr2], sub)


def _luma_gain(garment: np.ndarray, body: np.ndarray) -> float:
    """Brightness adaptation ratio (body → garment), clamped to ±25%.

    The garment keeps its own colours; only overall exposure follows the
    user's lighting. Full mean/std matching would recolour the outfit
    toward the user's clothes — the opposite of a character swap.
    """
    g = float(garment.mean()) if garment.size else 128.0
    b = float(body.mean()) if body.size else g
    if g < 1.0:
        return 1.0
    return float(np.clip(b / g, 0.75, 1.25))


class ReferenceCharacterSwap:
    """Reference-photo outfit swap for the Worker's frame loop.

    One instance per pipeline: ``set_reference`` once (detects the reference
    pose and caches its garment regions), then ``swap`` per frame.
    Thread-safe: the GUI thread sets the reference while the worker swaps.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ref_img: np.ndarray | None = None
        self._ref_segs: dict[str, list] | None = None
        self._pose_static = None
        self._pose_track = None
        self._mediapipe_broken = False

    # -- introspection for status messages -------------------------------
    @property
    def available(self) -> bool:
        """True when the machine could run the swap (cv2 + mediapipe)."""
        if not _CV2 or self._mediapipe_broken:
            return False
        try:
            import mediapipe  # noqa: F401

            return True
        except Exception:  # noqa: BLE001
            return False

    @property
    def has_reference(self) -> bool:
        with self._lock:
            return self._ref_img is not None and bool(self._ref_segs)

    # -- setup ------------------------------------------------------------
    def _ensure_poses(self):
        """(static_pose, tracking_pose) or (None, None) when unusable."""
        if self._mediapipe_broken or not _CV2:
            return None, None
        try:
            if self._pose_static is None:
                self._pose_static = _make_pose(static=True)
            if self._pose_track is None:
                self._pose_track = _make_pose(static=False)
            return self._pose_static, self._pose_track
        except Exception:  # noqa: BLE001 — no mediapipe / broken install
            self._mediapipe_broken = True
            return None, None

    def set_reference(self, image_bgr: np.ndarray) -> bool:
        """Prepare the reference photo. True when a usable body pose was found.

        Usable = shoulders AND hips visible — that is the minimum skeleton
        the torso garment needs. Arms are optional (they swap only when the
        joints are visible in the live frame too).
        """
        static, _ = self._ensure_poses()
        if static is None:
            return False
        detected = detect_pose_points(image_bgr, pose=static)
        segs = garment_segments(*detected) if detected else {}
        with self._lock:
            self._ref_img = image_bgr.copy() if segs.get("torso") else None
            self._ref_segs = segs if segs.get("torso") else None
        return bool(segs.get("torso"))

    def clear_reference(self) -> None:
        with self._lock:
            self._ref_img = None
            self._ref_segs = None

    # -- per frame ----------------------------------------------------------
    def swap(self, image_bgr: np.ndarray, matte: np.ndarray | None = None,
             strength: float = 1.0) -> np.ndarray | None:
        """The reference outfit on this frame, or None when it cannot apply.

        None is a *pause*, not an error: shoulders/hips out of frame, no
        body detected, or strength 0 — the worker keeps streaming and the
        status line says what to do instead of spamming errors.
        """
        with self._lock:
            ref_img, ref_segs = self._ref_img, self._ref_segs
        if ref_img is None or not ref_segs or not _CV2:
            return None
        if strength <= 0:
            return None
        _, live_pose = self._ensure_poses()
        if live_pose is None:
            return None
        detected = detect_pose_points(image_bgr, pose=live_pose)
        if detected is None:
            return None
        live_segs = garment_segments(*detected)
        if not live_segs.get("torso"):
            return None

        h, w = image_bgr.shape[:2]
        canvas = np.zeros((h, w, 3), dtype=np.float32)
        mask = np.zeros((h, w), dtype=np.float32)
        warped_any = False
        for seg, live_tris in live_segs.items():
            ref_tris = ref_segs.get(seg)
            if not ref_tris:
                continue          # segment not usable in the reference
            pairs = list(zip(ref_tris, live_tris))
            if not pairs:
                continue
            _warp_triangles(ref_img, canvas, mask, pairs)
            warped_any = True
        if not warped_any:
            return None

        m = cv2.GaussianBlur(mask, (0, 0), 6)
        if matte is not None:
            if matte.shape != (h, w):
                yi = (np.linspace(0, matte.shape[0] - 1, h)).astype(int)
                xi = (np.linspace(0, matte.shape[1] - 1, w)).astype(int)
                matte = matte[yi][:, xi]
            m = m * np.clip(matte, 0, 1)

        inside = mask > 0.5
        gain = _luma_gain(canvas[inside], image_bgr[inside])
        garment = np.clip(canvas * gain, 0, 255)

        alpha = np.clip(m, 0, 1)[..., None] * float(np.clip(strength, 0, 1))
        out = (image_bgr.astype(np.float32) * (1 - alpha)
               + garment * alpha).astype(np.uint8)
        return out

    def close(self) -> None:
        for pose in (self._pose_static, self._pose_track):
            if pose is not None:
                try:
                    pose.close()
                except Exception:  # noqa: BLE001
                    pass
        self._pose_static = self._pose_track = None
        self.clear_reference()
