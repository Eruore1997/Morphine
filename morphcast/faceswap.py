"""CPU face swap — the piece that makes "make me look like THIS" literal.

Everything before v1.8 recoloured the person toward the reference's palette;
no engine ever put the reference person's actual face on the user. This
module does exactly that, with zero GPU and zero extra model downloads:

1. MediaPipe FaceMesh (468 landmarks — the model ships inside the mediapipe
   wheel, fully offline) finds the face in the reference photo once, and in
   every camera frame.
2. OpenCV Delaunay-triangulates the live face's convex hull, warps each
   triangle of the reference face into place, and blends with
   ``cv2.seamlessClone`` (Poisson colour adaptation — the borrowed face
   adopts your lighting).
3. Graceful degradation everywhere: no mediapipe → unavailable (status says
   so); no face in the reference → ``set_reference`` returns False; no face
   in the live frame → ``swap`` returns None and the pipeline keeps flowing.

Dependencies: opencv-python (already a core requirement) + mediapipe (added
to requirements.txt in v1.8 — the same package that powers the person matte).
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


# ── landmark detection ────────────────────────────────────────────────────

def _make_mesh(static: bool):
    """FaceMesh instance. The landmark model is bundled in the wheel."""
    import mediapipe as mp

    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def detect_face_points(image_bgr: np.ndarray, mesh=None) -> np.ndarray | None:
    """Largest face in the image as (468, 2) float32 pixel coords, or None."""
    try:
        own = mesh is None
        if own:
            mesh = _make_mesh(static=True)
        rgb = np.ascontiguousarray(image_bgr[..., ::-1])
        result = mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        h, w = image_bgr.shape[:2]
        lm = result.multi_face_landmarks[0].landmark
        return np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
    except Exception:  # noqa: BLE001 — detection must never raise into the loop
        return None
    finally:
        # only close meshes we created ourselves for one-shot calls
        if mesh is not None and own:
            try:
                mesh.close()
            except Exception:  # noqa: BLE001
                pass


def face_bbox(points: np.ndarray) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of the 468-landmark face."""
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


# ── the warp core (pure OpenCV, no mediapipe needed — unit-testable) ──────

def _warp_triangle(src: np.ndarray, canvas: np.ndarray,
                   s_tri: np.ndarray, d_tri: np.ndarray) -> None:
    """Affine-warp one source triangle onto its destination triangle."""
    r1 = cv2.boundingRect(np.float32([s_tri]))
    r2 = cv2.boundingRect(np.float32([d_tri]))
    if r1[2] == 0 or r1[3] == 0 or r2[2] == 0 or r2[3] == 0:
        return
    s_off = np.float32([r1[0], r1[1]])
    d_off = np.float32([r2[0], r2[1]])
    s_crop = src[r1[1]:r1[1] + r1[3], r1[0]:r1[0] + r1[2]]
    mat = cv2.getAffineTransform(s_tri - s_off, d_tri - d_off)
    warped = cv2.warpAffine(s_crop, mat, (r2[2], r2[3]), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT101)
    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(d_tri - d_off), (1, 1, 1))
    region = canvas[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]]
    canvas[r2[1]:r2[1] + r2[3], r2[0]:r2[0] + r2[2]] = \
        region * (1 - mask) + warped.astype(np.float32) * mask


def _hull_tris(points: np.ndarray, rect_w: int, rect_h: int) -> list[tuple[int, int, int]]:
    """Delaunay triangle index triples over ALL face landmarks.

    ``points`` are the landmarks already shifted into the ROI frame. The
    triples index the ORIGINAL landmark array, so the same triangulation
    drives the source and destination triangles.

    Landmarks can be closer than 1 px — two of them rounding to the same
    integer coordinate would silently swallow an index in the coordinate→
    index map and, with dense meshes, filter out every triangle. So points
    are deduplicated first (first landmark wins, sub-pixel loss is void)
    and only unique points go into the subdivision.
    """
    pts = points.astype(np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0.5, rect_w - 0.5)
    pts[:, 1] = np.clip(pts[:, 1], 0.5, rect_h - 0.5)

    kept: dict[tuple[int, int], int] = {}
    order: list[tuple[float, float]] = []
    for i in range(len(pts)):
        x, y = float(pts[i, 0]), float(pts[i, 1])
        key = (int(round(x)), int(round(y)))
        if key in kept:
            continue
        kept[key] = i
        order.append((x, y))
    if len(order) < 3:
        return []

    subdiv = cv2.Subdiv2D((0, 0, rect_w, rect_h))
    subdiv.insert(order)

    tris: list[tuple[int, int, int]] = []
    for a, b, c in subdiv.getTriangleList().reshape(-1, 3, 2):
        idx: list[int] = []
        for x, y in (a, b, c):
            i = kept.get((int(round(float(x))), int(round(float(y)))))
            if i is None:
                idx = []
                break
            idx.append(i)
        if len(idx) == 3:
            tris.append((idx[0], idx[1], idx[2]))
    return tris


def _warp_face(src: np.ndarray, src_pts: np.ndarray,
               dst: np.ndarray, dst_pts: np.ndarray,
               strength: float = 1.0) -> np.ndarray:
    """Warp the src face onto the dst face; returns a copy of ``dst``.

    All work happens inside the destination face ROI, so the cost scales
    with face size (~200×200 px), not the frame. Blend order:
    seamlessClone (Poisson) when it accepts the mask, feathered alpha mix
    when the mask touches the ROI border (clone refuses there).
    """
    h, w = dst.shape[:2]
    out = dst.copy()

    x0, y0, x1, y1 = face_bbox(dst_pts)
    mx, my = (x1 - x0) * 0.18, (y1 - y0) * 0.18
    rx0 = max(0, int(x0 - mx))
    ry0 = max(0, int(y0 - my))
    rx1 = min(w, int(x1 + mx) + 1)
    ry1 = min(h, int(y1 + my) + 1)
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return out

    dst_crop = dst[ry0:ry1, rx0:rx1]
    shift = np.float32([rx0, ry0])
    dst_pts_roi = dst_pts - shift
    canvas = np.zeros(dst_crop.shape, dtype=np.float32)

    for i, j, k in _hull_tris(dst_pts_roi, rx1 - rx0, ry1 - ry0):
        _warp_triangle(src, canvas,
                       np.float32([src_pts[i], src_pts[j], src_pts[k]]),
                       np.float32([dst_pts_roi[i], dst_pts_roi[j], dst_pts_roi[k]]))

    mask = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(
        np.int32(np.clip(dst_pts_roi, 0, [rx1 - rx0 - 1, ry1 - ry0 - 1]))), 255)

    blended = None
    if _CV2 and canvas.any():
        try:
            mx0, my0, mw, mh = cv2.boundingRect(mask)
            center = (mx0 + mw // 2, my0 + mh // 2)
            blended = cv2.seamlessClone(
                np.clip(canvas, 0, 255).astype(np.uint8),
                dst_crop, mask, center, cv2.NORMAL_CLONE)
        except Exception:  # noqa: BLE001 — clone refuses border-touching masks
            blended = None
    if blended is None:
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 5)[..., None]
        blended = (dst_crop.astype(np.float32) * (1 - alpha)
                   + canvas * alpha).astype(np.uint8)

    s = float(np.clip(strength, 0.0, 1.0))
    out[ry0:ry1, rx0:rx1] = np.clip(
        dst_crop.astype(np.float32) * (1 - s) + blended.astype(np.float32) * s,
        0, 255).astype(np.uint8)
    return out


# ── live-loop wrapper ─────────────────────────────────────────────────────

class ReferenceFaceSwap:
    """Reference-photo face swap for the Worker's frame loop.

    One instance per pipeline: ``set_reference`` once (detects and caches the
    reference face + landmarks), then ``swap`` per frame. Thread-safe: the
    GUI thread sets the reference while the worker thread swaps.
    """

    def __init__(self, width: int = 960, height: int = 540) -> None:
        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._ref_img: np.ndarray | None = None
        self._ref_pts: np.ndarray | None = None
        self._ref_mesh = None
        self._live_mesh = None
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
            return self._ref_pts is not None and self._ref_img is not None

    # -- setup ------------------------------------------------------------
    def _ensure_meshes(self):
        """(ref_mesh, live_mesh) or (None, None) when mediapipe unusable."""
        if self._mediapipe_broken or not _CV2:
            return None, None
        try:
            if self._ref_mesh is None:
                self._ref_mesh = _make_mesh(static=True)
            if self._live_mesh is None:
                self._live_mesh = _make_mesh(static=False)
            return self._ref_mesh, self._live_mesh
        except Exception:  # noqa: BLE001 — no mediapipe / broken install
            self._mediapipe_broken = True
            return None, None

    def set_reference(self, image_bgr: np.ndarray) -> bool:
        """Prepare the reference photo. True when a face was found in it."""
        ref_mesh, _ = self._ensure_meshes()
        if ref_mesh is None:
            return False
        pts = detect_face_points(image_bgr, mesh=ref_mesh)
        with self._lock:
            self._ref_img = image_bgr.copy() if pts is not None else None
            self._ref_pts = pts
        return pts is not None

    def clear_reference(self) -> None:
        with self._lock:
            self._ref_img = None
            self._ref_pts = None

    # -- per frame ----------------------------------------------------------
    def swap(self, image_bgr: np.ndarray, strength: float = 1.0) -> np.ndarray | None:
        """Reference face on this frame, or None when no face is visible.

        None is a *pause*, not an error: the worker keeps streaming the
        camera and announces "look at the camera" once instead of spamming.
        """
        with self._lock:
            ref_img, ref_pts = self._ref_img, self._ref_pts
        if ref_img is None or ref_pts is None or not _CV2:
            return None
        if strength <= 0:
            return None
        _, live_mesh = self._ensure_meshes()
        if live_mesh is None:
            return None
        live_pts = detect_face_points(image_bgr, mesh=live_mesh)
        if live_pts is None:
            return None
        return _warp_face(ref_img, ref_pts, image_bgr, live_pts, strength)

    def close(self) -> None:
        for mesh in (self._ref_mesh, self._live_mesh):
            if mesh is not None:
                try:
                    mesh.close()
                except Exception:  # noqa: BLE001
                    pass
        self._ref_mesh = self._live_mesh = None
