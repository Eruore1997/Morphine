"""Publish this machine's webcam as an MJPEG stream — the laptop side of
the cloud-GPU mode.

    python scripts/publish_camera.py --port 8080 --camera 0

The GPU box (local or cloud) then pulls it:

    python -m morphcast --headless --source url:http://<this-machine-ip>:8080/stream.mjpeg \
        --engine rival-rt --output mjpeg --mjpeg-port 8081

Both machines need to reach each other (same LAN, or a tunnel such as
tailscale / ssh -R when the GPU box is in the cloud). Pure stdlib + opencv.
"""

from __future__ import annotations

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

_latest: bytes | None = None
_lock = threading.Lock()
_ok = True


def publisher(camera_index: int, width: int, height: int, fps: int) -> None:
    global _latest, _ok
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        print(f"[publish_camera] cannot open camera {camera_index}")
        _ok = False
        return
    print(f"[publish_camera] camera {camera_index} live on :{port}/stream.mjpeg (Ctrl+C to stop)")
    interval = 1.0 / max(fps, 1)

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.2)
            continue
        okj, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if okj:
            with _lock:
                _latest = buf.tobytes()
        time.sleep(interval)


def main() -> None:
    global port, quality
    parser = argparse.ArgumentParser(prog="publish_camera")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--quality", type=int, default=80)
    args = parser.parse_args()
    port = args.port
    quality = args.quality

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/stream.mjpeg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with _lock:
                            data = _latest
                        if data is not None:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                            self.wfile.write(data)
                            self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        threading.Event().wait(1.0 / max(args.fps, 1))
                except (ConnectionAbortedError, BrokenPipeError, OSError):
                    return
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b'<html><body style="margin:0;background:#111">'
                                 b'<img src="/stream.mjpeg" style="width:100%"></body></html>')

    threading.Thread(target=publisher,
                     args=(args.camera, args.width, args.height, args.fps),
                     daemon=True).start()
    if not _ok:
        raise SystemExit(1)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
