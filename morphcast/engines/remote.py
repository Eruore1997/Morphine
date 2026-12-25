"""Remote engine — Morphcast running on a cloud GPU box, frames over the wire.

The laptop keeps the camera, matte, lip guard, virtual camera and OBS output;
only ``transform()`` is offloaded: JPEG frame up, JPEG frame back, over one
keep-alive HTTP connection to ``morphcast.cloud_worker`` (bearer token auth).

Wire protocol (stdlib, curl-debuggable, no WebSocket dep):

  GET  /health                      → JSON (gpu, vram_mb, engine, version, …)
  POST /load    {json engine spec}  → JSON (loads/re-arms the worker engine)
  POST /reference   <jpeg body>     → JSON (reference image for the look)
  POST /transform?prompt=…&strength=…
        body: 4-byte big-endian N + N bytes image jpeg + optional matte jpeg
        → image/jpeg (the transformed frame)

Failure behaviour is "never kill the live loop": one reconnect+retry, then
frames pass through unmodified with a spoken status line — the stream keeps
running on the laptop until the box comes back.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.parse
from typing import Any

import cv2
import numpy as np

from ..gpu_route import CloudHealth, WORKER_VERSION
from ..stages import Frame
from .base import TransformEngine

MAX_BODY_BYTES = 16 * 1024 * 1024          # safety valve on responses


def encode_envelope(image_jpeg: bytes, matte_jpeg: bytes | None) -> bytes:
    """Frame envelope: len(image) + image + matte. Zero-length matte = none."""
    head = len(image_jpeg).to_bytes(4, "big")
    return head + image_jpeg + (matte_jpeg or b"")


def decode_envelope(body: bytes) -> tuple[bytes, bytes | None]:
    """Server side of the envelope; plain JPEG bodies (no 4-byte head) also work."""
    if len(body) <= 4:
        return body, None
    n = int.from_bytes(body[:4], "big")
    if n == 0 or n + 4 > len(body):          # not an envelope — plain jpeg
        return body, None
    image = body[4:4 + n]
    matte = body[4 + n:] or None
    return image, matte


class RemoteEngine(TransformEngine):
    """The engine dropdown stays the same — this one just lives somewhere else."""

    name = "remote"
    kind = "cloud"
    supports_reference = True

    def __init__(self, endpoint: str, token: str = "", worker_engine: str = "rival-rt",
                 engine_params: dict[str, Any] | None = None, width: int = 960,
                 height: int = 540, timeout_s: float = 4.0, load_timeout_s: float = 900.0,
                 jpeg_quality: int = 85, on_status=None) -> None:
        if "://" not in endpoint:
            endpoint = f"http://{endpoint}"
        self.url = urllib.parse.urlparse(endpoint)
        if self.url.scheme not in ("http", "https"):
            raise ValueError(f"worker endpoint must be http(s), got: {endpoint}")
        self.token = token
        self.worker_engine = worker_engine
        self.engine_params = dict(engine_params or {})
        self.width, self.height = width, height
        self.timeout_s = timeout_s
        self.load_timeout_s = load_timeout_s
        self.jpeg_quality = jpeg_quality
        self.on_status = on_status or (lambda msg: None)
        self._lock = threading.Lock()        # one connection, guarded
        self._conn: http.client.HTTPConnection | None = None
        self._health: CloudHealth | None = None
        self._rtt_ms = 0.0
        self._passthrough_announced = False
        self._last_prompt = ""
        self._last_strength = 0.6

    # -- connection plumbing -------------------------------------------------
    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        conn_cls = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        port = self.url.port or (443 if self.url.scheme == "https" else 80)
        conn = conn_cls(self.url.hostname, port, timeout=timeout)
        conn.timeout = timeout              # kept for the reuse-timeout check below
        return conn

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {"Accept": "image/jpeg, application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if extra:
            headers.update(extra)
        return headers

    def _request(self, method: str, path: str, body: bytes | None = None,
                 timeout: float | None = None, retry: bool = True) -> tuple[int, bytes]:
        """One request on the keep-alive connection; one silent reconnect+retry.

        A different timeout (the long /load) gets a fresh connection — the
        socket timeout is fixed at connect time, it cannot be changed after.
        """
        want = self.timeout_s if timeout is None else timeout
        with self._lock:
            conn = self._conn
            if conn is not None and conn.timeout != want:
                self._drop()
                conn = None
            body_headers = self._headers(
                {"Content-Length": str(len(body)) if body else "0"})
            full_path = self.url.path.rstrip("/") + path
            try:
                if conn is None:
                    conn = self._connect(want)
                    self._conn = conn
                conn.request(method, full_path, body=body, headers=body_headers)
                resp = conn.getresponse()
                return resp.status, resp.read(MAX_BODY_BYTES)
            except (OSError, http.client.HTTPException):
                # dead socket / dropped keep-alive: once, quietly
                self._drop()
                if not retry:
                    raise
                conn = self._connect(want)
                self._conn = conn
                conn.request(method, full_path, body=body, headers=body_headers)
                resp = conn.getresponse()
                return resp.status, resp.read(MAX_BODY_BYTES)

    def _drop(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:                # noqa: BLE001
                pass

    # -- engine contract -----------------------------------------------------
    def load(self) -> None:
        """Push the engine spec to the GPU box and wait for the weights."""
        spec = {"engine": self.worker_engine, **self.engine_params}
        status, body = self._request("POST", "/load", json.dumps(spec).encode("utf-8"),
                                     timeout=self.load_timeout_s)
        if status == 401:
            raise RuntimeError("worker rejected the token (HTTP 401) — check the shared secret "
                               "on both machines")
        if status != 200:
            detail = body.decode("utf-8", "replace")[:300]
            raise RuntimeError(f"worker failed to load '{self.worker_engine}' (HTTP {status}): {detail}")
        data = json.loads(body.decode("utf-8"))
        if data.get("ok") is not True:
            raise RuntimeError(f"worker load failed: {data.get('error', 'unknown error')}")
        self._read_health()
        if self._health is not None:
            self.on_status(f"cloud engine ready — {self._health.describe()}")

    def transform(self, frame: Frame, prompt: str, strength: float = 0.6) -> Frame:
        ok, out = self._transform_attempt(frame, prompt, strength)
        if ok:
            self._passthrough_announced = False
            return out
        # one retry after a fresh connection, then pass the frame through
        ok, out = self._transform_attempt(frame, prompt, strength, fresh=True)
        if ok:
            self._passthrough_announced = False
            return out
        if not self._passthrough_announced:
            self._passthrough_announced = True
            self.on_status("cloud worker unreachable — passing frames through unmodified "
                           "(retrying in the background)")
        frame.meta["cloud_passthrough"] = True
        return frame

    def _transform_attempt(self, frame: Frame, prompt: str, strength: float,
                           fresh: bool = False) -> tuple[bool, Frame]:
        try:
            if fresh:
                self._drop()
            img_jpeg = cv2.imencode(".jpg", frame.image,
                                    [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])[1].tobytes()
            matte_jpeg = None
            if frame.matte is not None:
                matte_u8 = np.clip(frame.matte * 255.0, 0, 255).astype(np.uint8)
                matte_jpeg = cv2.imencode(".jpg", matte_u8,
                                          [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            query = urllib.parse.urlencode({"prompt": prompt, "strength": f"{strength:.3f}"})
            t0 = time.perf_counter()
            status, body = self._request("POST", f"/transform?{query}",
                                         encode_envelope(img_jpeg, matte_jpeg))
            self._rtt_ms = (time.perf_counter() - t0) * 1000.0
            if status != 200 or not body:
                return False, frame
            out = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
            if out is None:
                return False, frame
            meta = dict(frame.meta)
            meta["cloud_rtt_ms"] = self._rtt_ms
            meta.pop("cloud_passthrough", None)
            return True, Frame(image=out, matte=frame.matte, meta=meta)
        except Exception:                    # noqa: BLE001 — network noise is a normal state
            return False, frame

    def set_reference(self, image_bgr: "np.ndarray | None") -> None:
        """Forward the reference photo to the worker engine (make me look like THIS)."""
        self._reference = image_bgr
        try:
            if image_bgr is None:
                self._request("POST", "/clear-reference", b"")
                return
            jpeg = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            status, _ = self._request("POST", "/reference", jpeg)
            if status == 200:
                self.on_status("reference image sent to the cloud engine")
        except Exception as exc:             # noqa: BLE001
            self.on_status(f"could not send reference to the worker: {exc}")

    def warmup(self, frame: Frame) -> None:
        pass                                 # the worker warms itself up during /load

    def stats(self) -> dict[str, Any]:
        stats = {"engine": self.name, "kind": self.kind,
                 "worker_engine": self.worker_engine, "endpoint": self.url.netloc,
                 "rtt_ms": round(self._rtt_ms, 1)}
        if self._health is not None:
            stats["worker_gpu"] = self._health.gpu
            stats["worker_vram_mb"] = self._health.vram_mb
            stats["worker_frames"] = self._health.frames
        return stats

    def refresh_health(self) -> CloudHealth | None:
        """Poll /health (GUI Check button, periodic stats). None = unreachable."""
        self._read_health()
        return self._health

    def _read_health(self) -> None:
        try:
            status, body = self._request("GET", "/health")
            if status != 200:
                self._health = None
                return
            data = json.loads(body.decode("utf-8"))
            if data.get("version") != WORKER_VERSION:
                self.on_status(f"worker protocol mismatch: box v{data.get('version')} "
                               f"vs app v{WORKER_VERSION} — update the repo on both machines")
            self._health = CloudHealth(
                gpu=str(data.get("gpu", "unknown")), vram_mb=int(data.get("vram_mb", 0)),
                engine=str(data.get("engine", "")), engine_loaded=bool(data.get("engine_loaded")),
                loading=bool(data.get("loading", False)), version=int(data.get("version", 0)),
                rtt_ms=self._rtt_ms or float(data.get("probe_rtt_ms", 0.0)),
                frames=int(data.get("frames", 0)), has_reference=bool(data.get("has_reference")))
        except Exception:                    # noqa: BLE001
            self._health = None

    def close(self) -> None:
        self._drop()


__all__ = ["RemoteEngine", "encode_envelope", "decode_envelope"]
