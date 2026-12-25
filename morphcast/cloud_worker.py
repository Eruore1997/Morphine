"""Morphcast cloud worker — run this on the GPU box, point the app at it.

    python -m morphcast.cloud_worker --engine rival-rt --port 8090 --token <secret>

What it does: keeps ONE Morphcast engine loaded on the GPU and transforms
frames it receives from your laptop (or any machine). Everything else —
camera capture, person matte, lip-sync guard, virtual camera, OBS output —
stays on the machine you sit at.

Endpoints (all stdlib HTTP, keep-alive; frames are JPEG):

  GET  /health                      → JSON: gpu, vram_mb, engine, version, frames
  POST /load    {json engine spec}  → JSON: (re)load the engine with new weights/knobs
  POST /reference   <jpeg body>     → JSON: reference image ("make me look like THIS")
  POST /clear-reference             → JSON: drop the reference
  POST /transform?prompt=…&strength=…
        body: 4-byte big-endian N + N bytes image jpeg + optional matte jpeg
        → image/jpeg

Auth: send the same --token on both machines (Authorization: Bearer …).
No token flag = auth disabled (fine on a private tunnel, never on 0.0.0.0).

Keep the box private: run it behind Tailscale / WireGuard / an SSH tunnel.
The MJPEG-style endpoints trust their caller by design.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from .config import EngineConfig
from .engines import ENGINE_INFO, build_engine
from .gpu_route import WORKER_VERSION, local_gpu_info, check_bearer
from .stages import Frame

MAX_BODY_BYTES = 24 * 1024 * 1024         # a frame envelope stays well under this


class WorkerState:
    """One engine, one GPU, serialized access (threaded HTTP server)."""

    def __init__(self, engine_id: str, cfg: EngineConfig, token: str,
                 max_width: int, max_height: int) -> None:
        self.engine_id = engine_id
        self.cfg = cfg
        self.cfg.engine = engine_id
        self.token = token
        self.max_width, self.max_height = max_width, max_height
        self.engine = None
        self.lock = threading.Lock()         # transforms are serialized on the GPU
        self.frames = 0
        self.has_reference = False
        self.loading = False
        self.last_error = ""
        self.started = time.time()

    def load(self, spec: dict) -> str:
        """(Re)arm the worker engine from a JSON spec the client sent."""
        with self.lock:
            self.loading = True
            self.last_error = ""
            try:
                params = {k: v for k, v in spec.items() if k != "engine" and hasattr(self.cfg, k)}
                cfg = EngineConfig(**{**asdict(self.cfg), **params})
                engine_id = str(spec.get("engine") or self.cfg.engine)
                if engine_id not in ENGINE_INFO:
                    return f"unknown engine '{engine_id}'"
                if engine_id == "lucy-api":
                    return "lucy-api is the hosted-API slot, not a worker engine"
                engine = build_engine(engine_id, cfg)
                engine.load()
                old = self.engine
                self.engine, self.engine_id, self.cfg = engine, engine_id, cfg
                self.has_reference = False
                del old
                return ""
            except Exception as exc:         # noqa: BLE001 — the message travels to the client
                self.last_error = f"{type(exc).__name__}: {exc}"
                return self.last_error
            finally:
                self.loading = False


class WorkerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"            # keep-alive: one connection for the frame loop
    state: WorkerState                       # injected by serve()
    server_version = f"MorphcastWorker/{WORKER_VERSION}"

    # -- quiet logging -------------------------------------------------------
    def log_message(self, fmt: str, *args) -> None:
        """Default: silent — a 30 fps frame loop would flood the console.
        Set MORPHCAST_WORKER_LOG=1 to see every request line."""
        if os.environ.get("MORPHCAST_WORKER_LOG"):
            sys.stderr.write("[worker] %s\n" % (fmt % args))

    # -- auth ----------------------------------------------------------------
    def _authorized(self) -> bool:
        return check_bearer(self.headers.get("Authorization"), self.state.token)

    def _deny(self) -> None:
        self._json(401, {"ok": False, "error": "bad or missing token"})

    # -- responders ----------------------------------------------------------
    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> bytes | None:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            self._json(413, {"ok": False, "error": f"body too large ({length} bytes)"})
            return None
        return self.rfile.read(length)

    def gpu_names(self) -> tuple[str, int]:
        info = local_gpu_info()
        if info is not None:
            return info.name, info.vram_mb
        return "cpu", 0

    # -- GET -----------------------------------------------------------------
    def do_GET(self) -> None:                # noqa: N802 — stdlib naming
        path = self.path.split("?")[0]
        if path != "/health":
            self._json(404, {"ok": False, "error": "unknown path"})
            return
        if not self._authorized():
            self._deny()
            return
        gpu, vram = self.gpu_names()
        state = self.state
        self._json(200, {
            "ok": True, "version": WORKER_VERSION,
            "gpu": gpu, "vram_mb": vram,
            "engine": state.engine_id, "engine_loaded": state.engine is not None,
            "loading": state.loading, "frames": state.frames,
            "has_reference": state.has_reference,
            "last_error": state.last_error, "uptime_s": round(time.time() - state.started, 1),
        })

    # -- POST ----------------------------------------------------------------
    def do_POST(self) -> None:               # noqa: N802 — stdlib naming
        path, _, query = self.path.partition("?")
        if not self._authorized():
            self._deny()
            return

        if path == "/load":
            body = self._read_body()
            if body is None:
                return
            try:
                spec = json.loads(body.decode("utf-8"))
            except Exception:                # noqa: BLE001
                self._json(400, {"ok": False, "error": "bad JSON in /load"})
                return
            state = self.state
            t0 = time.time()
            error = state.load(spec)
            took = round(time.time() - t0, 1)
            if error:
                self._json(500, {"ok": False, "error": error, "load_seconds": took})
            else:
                self._json(200, {"ok": True, "engine": state.engine_id, "load_seconds": took})
            return

        if path == "/reference":
            body = self._read_body()
            if body is None:
                return
            image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                self._json(400, {"ok": False, "error": "could not decode reference jpeg"})
                return
            engine = self.state.engine
            if engine is None:
                self._json(503, {"ok": False, "error": "no engine loaded — POST /load first"})
                return
            self.state.lock.acquire()
            try:
                engine.set_reference(image)
                self.state.has_reference = True
            finally:
                self.state.lock.release()
            self._json(200, {"ok": True, "reference": True})
            return

        if path == "/clear-reference":
            engine = self.state.engine
            if engine is not None:
                self.state.lock.acquire()
                try:
                    engine.set_reference(None)
                    self.state.has_reference = False
                finally:
                    self.state.lock.release()
            self._json(200, {"ok": True, "reference": False})
            return

        if path == "/transform":
            engine = self.state.engine
            if engine is None:
                self._json(503, {"ok": False, "error": "no engine loaded — POST /load first"})
                return
            body = self._read_body()
            if body is None:
                return
            params = dict(part.split("=", 1) for part in query.split("&") if "=" in part)
            prompt = params.get("prompt", "original")
            try:
                strength = float(params.get("strength", "0.6"))
            except ValueError:
                strength = 0.6

            head = int.from_bytes(body[:4], "big") if len(body) > 4 else 0
            if 0 < head < len(body) - 4:      # envelope: len(image) + image + matte
                img_bytes, matte_bytes = body[4:4 + head], body[4 + head:]
            else:
                img_bytes, matte_bytes = body, None
            image = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                self._json(400, {"ok": False, "error": "could not decode frame jpeg"})
                return
            if (image.shape[1] > self.state.max_width or image.shape[0] > self.state.max_height):
                scale = min(self.state.max_width / image.shape[1], self.state.max_height / image.shape[0])
                image = cv2.resize(image, (max(1, int(image.shape[1] * scale)),
                                           max(1, int(image.shape[0] * scale))))

            matte = None
            if matte_bytes:
                raw = cv2.imdecode(np.frombuffer(matte_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if raw is not None:
                    matte = cv2.resize(raw, (image.shape[1], image.shape[0])).astype(np.float32) / 255.0

            t0 = time.perf_counter()
            self.state.lock.acquire()
            try:
                out = engine.transform(Frame(image=image, matte=matte), prompt, strength=strength)
                self.state.frames += 1
            except Exception as exc:          # noqa: BLE001 — a bad frame must not kill the worker
                self.state.last_error = f"{type(exc).__name__}: {exc}"
                self._json(500, {"ok": False, "error": self.state.last_error})
                return
            finally:
                self.state.lock.release()
            encode = cv2.imencode(".jpg", out.image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(encode)))
            self.send_header("X-Worker-Ms", f"{(time.perf_counter() - t0) * 1000.0:.1f}")
            self.end_headers()
            self.wfile.write(encode)
            return

        self._json(404, {"ok": False, "error": "unknown path"})


def serve(args: argparse.Namespace) -> int:
    cfg = EngineConfig(width=args.max_width, height=args.max_height, fps=args.fps,
                       quantization=args.quantization or "none",
                       low_vram=args.low_vram, model_id=args.model_id or "")
    state = WorkerState(args.engine, cfg, args.token, args.max_width, args.max_height)

    info = local_gpu_info()
    if info is not None:
        print(f"[worker] gpu box: {info.name} ({info.vram_mb / 1024:.1f} GB)")
    else:
        print("[worker] gpu box: no NVIDIA card visible — only the lightweight engine will work")
    print(f"[worker] loading engine '{args.engine}' — first load downloads weights, this can take a while…")
    state.loading = True
    error = state.load({"engine": args.engine})
    if error:
        print(f"[worker] WARNING: engine failed to load: {error}")
        print("[worker] the box stays up — POST /load can retry or pick another engine")
    else:
        print(f"[worker] engine '{args.engine}' ready")

    handler = type("BoundWorkerHandler", (WorkerHandler,), {"state": state})
    server = ThreadingHTTPServer((args.host, args.port), handler)
    auth_note = "token auth ON" if args.token else "token auth OFF (private network only!)"
    print(f"[worker] serving on http://{args.host}:{args.port} — {auth_note}")
    print("[worker] point Morphcast at it: CLOUD GPU panel → http://<this-box>:8090 (+ same token)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[worker] shutting down")
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="morphcast.cloud_worker",
        description="Morphcast GPU worker — loads one engine, transforms frames for the laptop")
    parser.add_argument("--engine", default="rival-rt", choices=list(ENGINE_INFO),
                        help="engine kept resident on the GPU (default rival-rt)")
    parser.add_argument("--host", default="0.0.0.0", help="bind address (default all interfaces)")
    parser.add_argument("--port", type=int, default=8090, help="TCP port (default 8090)")
    parser.add_argument("--token", default="", help="shared secret; empty = no auth (private network only)")
    parser.add_argument("--max-width", type=int, default=960, help="frames are resized down to this")
    parser.add_argument("--max-height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--quantization", default=None, choices=["none", "fp8", "gguf"])
    parser.add_argument("--low-vram", action="store_true", help="diffusers CPU offload for 8-12 GB cards")
    parser.add_argument("--model-id", default="", help="override the engine's model id")
    args = parser.parse_args(argv)
    return serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
