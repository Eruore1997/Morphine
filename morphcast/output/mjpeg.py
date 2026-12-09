"""MJPEG stream output — serve the transformed camera over HTTP.

Use case: Morphcast runs on a cloud GPU box (or any machine without a
desktop session) and OBS — on your laptop — consumes the stream as a
*Media Source* (`http://host:8081/stream.mjpeg`) or Browser Source
(`http://host:8081/`). Also handy for a quick phone check.

Pure stdlib HTTP + JPEG encoding via opencv; no extra dependencies.
"""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from ..stages import Frame


class MjpegStreamOutput:
    name = "mjpeg"

    def __init__(self, port: int = 8081, host: str = "0.0.0.0", fps: int = 30,
                 quality: int = 80) -> None:
        self.port = port
        self.host = host
        self.fps = fps
        self.quality = quality
        self._latest: bytes | None = None
        self._jpeg = None
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # ── server ────────────────────────────────────────────────────────────
    def open(self) -> None:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # silence request spam
                pass

            def do_GET(self) -> None:
                if self.path == "/stream.mjpeg":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        while True:
                            with outer._lock:
                                data = outer._latest
                            if data is not None:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                                self.wfile.write(data)
                                self.wfile.write(b"\r\n")
                            self.wfile.flush()
                            threading.Event().wait(1.0 / max(outer.fps, 1))
                    except (ConnectionAbortedError, BrokenPipeError, OSError):
                        return
                else:
                    body = (f'<html><body style="margin:0;background:#111">'
                            f'<img src="/stream.mjpeg" style="width:100%">'
                            f'</body></html>').encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print(f"[morphcast] MJPEG stream: http://{self.host}:{self.port}/stream.mjpeg "
              f"(OBS → Media Source)")

    def write(self, frame: Frame) -> None:
        if self._server is None:
            self.open()
        if self._jpeg is None:
            import cv2  # lazy

            self._jpeg = cv2
        ok, buf = self._jpeg.imencode(".jpg", frame.image,
                                      [int(self._jpeg.IMWRITE_JPEG_QUALITY), self.quality])
        if ok:
            with self._lock:
                self._latest = buf.tobytes()

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server = None
