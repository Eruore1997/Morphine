"""Cloud GPU offload — worker, remote engine and routing regression tests.

v1.9.0 adds the cloud path: morphcast.cloud_worker runs on a rented GPU box,
RemoteEngine ships JPEG frames to it, gpu_route.auto picks the stronger GPU.
Everything here runs on the CPU with the lightweight engine — a real worker
spins up on 127.0.0.1 on a random port, no GPU, no torch, no external
network. The heavier failure modes (dead endpoint, wrong token, engine not
loaded) are covered too: the loop must degrade to passthrough, never crash.
"""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from morphcast.cloud_worker import WorkerHandler, WorkerState
from morphcast.config import EngineConfig
from morphcast.engines.remote import RemoteEngine, decode_envelope, encode_envelope
from morphcast.gpu_route import (CloudHealth, Decision, GpuInfo, WORKER_VERSION,
                                 check_token, decide, probe_cloud)
from morphcast.stages import Frame

W, H = 160, 90                                # small worker frames, fast on CPU
TOKEN = "unit-test-secret"


def make_frame(colour: tuple = (40, 80, 160), matte_value: float | None = 0.9) -> Frame:
    image = np.zeros((H, W, 3), dtype=np.uint8)
    image[..., :] = colour
    matte = None
    if matte_value is not None:
        matte = np.full((H, W), matte_value, dtype=np.float32)
    return Frame(image=image, matte=matte)


# ── the real worker, booted in-process on a random port ─────────────────────
def boot_worker(token: str = "", load_engine: bool = True) -> ThreadingHTTPServer:
    state = WorkerState("lightweight", EngineConfig(width=W, height=H), token, W, H)
    if load_engine:
        error = state.load({"engine": "lightweight"})
        assert error == "", f"worker engine failed to load: {error}"
    handler = type("BoundHandler", (WorkerHandler,), {"state": state})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture(scope="module")
def worker_url() -> str:
    server = boot_worker()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def auth_worker_url() -> str:
    server = boot_worker(token=TOKEN)
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def idle_worker_url() -> str:
    """Worker WITHOUT a loaded engine — /transform must answer 503."""
    server = boot_worker(load_engine=False)
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


# ── health ───────────────────────────────────────────────────────────────────
def test_health_shape(worker_url: str) -> None:
    health = probe_cloud(worker_url, timeout=5.0)
    assert health is not None, "worker did not answer /health"
    assert health.engine == "lightweight"
    assert health.engine_loaded is True
    assert health.version == WORKER_VERSION
    assert health.vram_mb >= 0
    assert health.rtt_ms > 0
    assert health.frames == 0


def test_check_token_message(worker_url: str) -> None:
    ok, message = check_token(worker_url, "", timeout=5.0)
    assert ok is True
    assert "lightweight" in message


def test_check_token_down_endpoint() -> None:
    ok, message = check_token("http://127.0.0.1:9", "", timeout=1.0)
    assert ok is False
    assert "no answer" in message


# ── the full client round trip ───────────────────────────────────────────────
def test_remote_engine_load_and_transform(worker_url: str) -> None:
    engine = RemoteEngine(worker_url, worker_engine="lightweight",
                          width=W, height=H, timeout_s=10.0)
    engine.load()                              # must not raise
    frame = make_frame()
    out = engine.transform(frame, "Change the outfit to a test uniform", strength=0.5)
    assert out.image.shape == frame.image.shape
    assert out.image.dtype == np.uint8
    assert out.image.ndim == 3 and out.image.shape[2] == 3
    assert out.meta.get("cloud_rtt_ms", 0) > 0
    assert "cloud_passthrough" not in out.meta
    health = engine.refresh_health()
    assert health is not None and health.frames >= 1
    stats = engine.stats()
    assert stats["worker_engine"] == "lightweight"
    assert stats["endpoint"].endswith(str(server_port(worker_url)))
    engine.close()


def server_port(url: str) -> int:
    return int(url.rsplit(":", 1)[1])


def test_remote_engine_matte_travels(worker_url: str) -> None:
    """The person matte rides along in the envelope and survives the wire."""
    engine = RemoteEngine(worker_url, worker_engine="lightweight",
                          width=W, height=H, timeout_s=10.0)
    engine.load()
    frame = make_frame(matte_value=0.5)
    out = engine.transform(frame, "original", strength=0.0)
    assert out.matte is not None and float(out.matte.mean()) == pytest.approx(0.5, abs=0.2)
    engine.close()


def test_reference_trips_worker_flag(worker_url: str) -> None:
    engine = RemoteEngine(worker_url, worker_engine="lightweight",
                          width=W, height=H, timeout_s=10.0)
    engine.load()
    engine.set_reference(make_frame((10, 200, 30)).image)
    health = engine.refresh_health()
    assert health is not None and health.has_reference is True
    engine.set_reference(None)                 # clear — worker drops it
    health = engine.refresh_health()
    assert health is not None and health.has_reference is False
    engine.close()


# ── auth ─────────────────────────────────────────────────────────────────────
def test_wrong_token_is_rejected(auth_worker_url: str) -> None:
    engine = RemoteEngine(auth_worker_url, token="not-the-secret",
                          worker_engine="lightweight", width=W, height=H,
                          timeout_s=10.0, load_timeout_s=10.0)
    with pytest.raises(RuntimeError, match="401"):
        engine.load()


def test_correct_token_passes(auth_worker_url: str) -> None:
    engine = RemoteEngine(auth_worker_url, token=TOKEN,
                          worker_engine="lightweight", width=W, height=H,
                          timeout_s=10.0)
    engine.load()
    out = engine.transform(make_frame(), "original")
    assert out.image.shape == (H, W, 3)
    engine.close()


def test_probe_without_token_sees_nothing(auth_worker_url: str) -> None:
    assert probe_cloud(auth_worker_url, token="", timeout=5.0) is None
    assert probe_cloud(auth_worker_url, token=TOKEN, timeout=5.0) is not None


# ── failure modes: the live loop must survive all of these ──────────────────
def test_idle_worker_transform_passes_through(idle_worker_url: str) -> None:
    """No engine loaded on the box (503) → passthrough frame, meta flag set."""
    engine = RemoteEngine(idle_worker_url, worker_engine="lightweight",
                          width=W, height=H, timeout_s=5.0)
    frame = make_frame()
    out = engine.transform(frame, "original")
    assert out is frame                        # same object — untouched pixels
    assert out.meta.get("cloud_passthrough") is True


def test_dead_endpoint_passes_through() -> None:
    """Box unreachable → two quick attempts, then passthrough; never raises."""
    engine = RemoteEngine("http://127.0.0.1:9", worker_engine="lightweight",
                          width=W, height=H, timeout_s=1.0, load_timeout_s=1.0)
    frame = make_frame()
    out = engine.transform(frame, "original")
    assert out is frame
    assert out.meta.get("cloud_passthrough") is True


def test_load_unknown_engine_raises(worker_url: str) -> None:
    engine = RemoteEngine(worker_url, worker_engine="not-an-engine",
                          width=W, height=H, timeout_s=5.0, load_timeout_s=5.0)
    with pytest.raises(RuntimeError, match="unknown engine"):
        engine.load()


# ── wire format ──────────────────────────────────────────────────────────────
def test_envelope_round_trip() -> None:
    image = b"jpeg-bytes-here"
    matte = b"matte-jpeg"
    body = encode_envelope(image, matte)
    assert decode_envelope(body) == (image, matte)
    assert decode_envelope(encode_envelope(image, None)) == (image, None)


def test_envelope_plain_jpeg_compat() -> None:
    """A bare JPEG body (no 4-byte head) still decodes — curl-debuggable."""
    plain = bytes([0xFF, 0xD8, 0xFF, 0xE0]) + b"rest-of-jpeg"
    assert decode_envelope(plain) == (plain, None)


def test_worker_resizes_oversized_frames(worker_url: str) -> None:
    """Frames bigger than the worker max are resized down, protecting VRAM."""
    import http.client

    url = worker_url.replace("http://", "")
    host, port = url.split(":")
    big = np.zeros((240, 426, 3), dtype=np.uint8)
    big[..., :] = (90, 140, 40)
    jpeg = cv2.imencode(".jpg", big)[1].tobytes()
    conn = http.client.HTTPConnection(host, int(port), timeout=10.0)
    conn.request("POST", f"/transform?prompt=original&strength=0.0", body=jpeg,
                 headers={"Content-Type": "image/jpeg"})
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    assert resp.status == 200
    out = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert out is not None
    assert out.shape[0] <= H and out.shape[1] <= W


# ── routing rule (pure, no I/O) ──────────────────────────────────────────────
def local_gpu(name: str = "RTX 4090", gb: float = 24.0) -> GpuInfo:
    return GpuInfo(name=name, vram_mb=int(gb * 1024), source="test")


def cloud_ok(gb: float = 24.0, gpu: str = "A100") -> CloudHealth:
    return CloudHealth(gpu=gpu, vram_mb=int(gb * 1024), engine="rival-rt",
                       engine_loaded=True, version=WORKER_VERSION, rtt_ms=40.0)


def test_auto_no_local_gpu_routes_to_cloud() -> None:
    d = decide(None, cloud_ok(24.0), "auto")
    assert d.target == "cloud"
    assert "no local GPU" in d.reason


def test_auto_bigger_cloud_wins() -> None:
    d = decide(local_gpu("RTX 3050", 8.0), cloud_ok(24.0), "auto")
    assert d.target == "cloud"
    assert "beats" in d.reason


def test_auto_equal_cards_stay_local() -> None:
    """A same-size card at home wins — no hourly bill for nothing."""
    d = decide(local_gpu("RTX 4090", 24.0), cloud_ok(24.0), "auto")
    assert d.target == "local"
    assert "saving the hourly bill" in d.reason


def test_auto_small_cloud_advantage_stays_local() -> None:
    """2 GB margin: 24 vs 26 GB is a rounding error, not an offload."""
    d = decide(local_gpu("RTX 4090", 24.0), cloud_ok(25.5), "auto")
    assert d.target == "local"


def test_auto_unreachable_cloud_stays_local() -> None:
    d = decide(local_gpu("RTX 3060", 6.0), None, "auto")
    assert d.target == "local"
    assert "not configured or unreachable" in d.reason


def test_manual_modes() -> None:
    assert decide(local_gpu(), cloud_ok(64.0), "local").target == "local"
    assert decide(local_gpu(), cloud_ok(64.0), "cloud").target == "cloud"
    d = decide(local_gpu(), None, "cloud")
    assert d.target == "local" and "did not answer" in d.reason


def test_decision_shape() -> None:
    d = Decision(target="local", reason="x")
    assert d.probed is False
