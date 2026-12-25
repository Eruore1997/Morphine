"""GPU routing — decide where the transform runs: this computer or the cloud box.

Three compute modes (EngineConfig / GUI CLOUD GPU panel):

- ``local``  — always this machine (the classic Morphcast build).
- ``cloud``  — always the GPU box running ``morphcast.cloud_worker``.
- ``auto``   — probe both, pick the stronger one. The cloud box wins when
  there is no local GPU at all, or when its VRAM beats the local card by
  ``margin_mb`` (default 2 GB — a rented A100 should not lose to a laptop
  3050 by a rounding error, but an equal 4090 at home saves the hourly bill).

Detection never crashes and never downloads anything: torch if it happens
to be installed, else ``nvidia-smi``, else "no GPU". A failed cloud probe
returns ``None`` — the caller falls back to local with a spoken reason.
"""

from __future__ import annotations

import hmac
import http.client
import json
import subprocess
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

WORKER_VERSION = 1          # bump when the /health or frame envelope format changes
DEFAULT_MARGIN_MB = 2048    # auto mode: cloud must beat local VRAM by this much


@dataclass
class GpuInfo:
    """A local CUDA card (or the absence of one)."""

    name: str
    vram_mb: int
    source: str                              # "torch" | "nvidia-smi"

    def describe(self) -> str:
        return f"{self.name} ({self.vram_mb / 1024:.1f} GB)"


@dataclass
class CloudHealth:
    """What the worker answered on GET /health (None fields = unknown)."""

    gpu: str
    vram_mb: int
    engine: str
    engine_loaded: bool
    version: int
    rtt_ms: float
    frames: int = 0
    has_reference: bool = False
    loading: bool = False

    def describe(self) -> str:
        engine_state = "ready" if self.engine_loaded else ("loading…" if self.loading else "idle")
        return (f"{self.gpu} ({self.vram_mb / 1024:.1f} GB) · engine {self.engine} "
                f"[{engine_state}] · {self.rtt_ms:.0f} ms")


@dataclass
class Decision:
    target: str                              # "local" | "cloud"
    reason: str
    probed: bool = False                     # did we actually hit the network?


# ── local GPU detection ──────────────────────────────────────────────────────────────
def local_gpu_info() -> GpuInfo | None:
    """The local NVIDIA card, or None. torch first (exact), nvidia-smi second."""
    try:
        import torch                         # not a requirement — CPU installs skip this

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return GpuInfo(name=props.name,
                           vram_mb=int(props.total_memory / (1024 * 1024)),
                           source="torch")
    except Exception:                        # noqa: BLE001 — detection must never raise
        pass

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5.0, check=True)
        line = out.stdout.strip().splitlines()[0]
        name, total = [part.strip() for part in line.split(",")]
        return GpuInfo(name=name, vram_mb=int(float(total)), source="nvidia-smi")
    except Exception:                        # noqa: BLE001
        return None


# ── cloud worker probe ──────────────────────────────────────────────────────────
def _health_request(endpoint: str, token: str, timeout: float) -> tuple[dict[str, Any], float]:
    """GET /health with a fresh short-lived connection. Returns (json, rtt_ms)."""
    url = urllib.parse.urlparse(endpoint if "://" in endpoint else f"http://{endpoint}")
    if url.scheme not in ("http", "https"):
        raise ValueError(f"unsupported worker scheme: {url.scheme or 'none'} (use http:// or https://)")
    conn_cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(url.hostname, url.port or (443 if url.scheme == "https" else 80), timeout=timeout)
    t0 = time.perf_counter()
    try:
        path = url.path.rstrip("/") + "/health"
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read()
        rtt = (time.perf_counter() - t0) * 1000.0
        if resp.status != 200:
            raise RuntimeError(f"worker answered HTTP {resp.status}")
        return json.loads(body.decode("utf-8")), rtt
    finally:
        conn.close()


def probe_cloud(endpoint: str, token: str = "", timeout: float = 2.5) -> CloudHealth | None:
    """Ask the GPU box who it is. None = unreachable / bad token / bad URL."""
    if not endpoint:
        return None
    try:
        data, rtt = _health_request(endpoint, token, timeout)
        return CloudHealth(
            gpu=str(data.get("gpu", "unknown")),
            vram_mb=int(data.get("vram_mb", 0)),
            engine=str(data.get("engine", "")),
            engine_loaded=bool(data.get("engine_loaded", False)),
            loading=bool(data.get("loading", False)),
            version=int(data.get("version", 0)),
            rtt_ms=rtt,
            frames=int(data.get("frames", 0)),
            has_reference=bool(data.get("has_reference", False)),
        )
    except Exception:                        # noqa: BLE001 — unreachable is a normal state
        return None


def check_token(endpoint: str, token: str = "", timeout: float = 2.5) -> tuple[bool, str]:
    """Human-readable one-shot check for the GUI 'Check' button / --cloud-status."""
    health = probe_cloud(endpoint, token, timeout)
    if health is None:
        return False, (f"no answer from {endpoint or '(no endpoint set)'} — is the worker "
                       "running on the GPU box? (python -m morphcast.cloud_worker)")
    if health.version != WORKER_VERSION:
        return False, (f"worker protocol mismatch: box speaks v{health.version}, "
                       f"this app speaks v{WORKER_VERSION} — update the repo on both machines")
    return True, health.describe()


# ── the decision ─────────────────────────────────────────────────────────────
def decide(local: GpuInfo | None, cloud: CloudHealth | None,
           mode: str = "auto", margin_mb: int = DEFAULT_MARGIN_MB) -> Decision:
    """Pure routing rule — unit-tested, no I/O. mode: auto | local | cloud."""
    mode = (mode or "auto").lower()
    if mode == "local":
        return Decision("local", "compute mode: this computer (manual)")
    if mode == "cloud":
        if cloud is None:
            return Decision("local", "compute mode: cloud box, but it did not answer — "
                                     "running locally until it does")
        return Decision("cloud", f"compute mode: cloud GPU box (manual) — {cloud.describe()}")

    # auto
    if cloud is None:
        return Decision("local", "auto: cloud box not configured or unreachable — this computer")
    if local is None:
        return Decision("cloud", f"auto: no local GPU — offloading to {cloud.describe()}")
    if cloud.vram_mb > local.vram_mb + margin_mb:
        return Decision("cloud", f"auto: cloud {cloud.gpu} {cloud.vram_mb / 1024:.1f} GB beats "
                                 f"local {local.name} {local.vram_mb / 1024:.1f} GB — offloading")
    return Decision("local", f"auto: local {local.name} {local.vram_mb / 1024:.1f} GB is a match "
                             f"for the cloud box — saving the hourly bill")


def resolve(cfg) -> Decision:
    """Full pipeline decision from a PipelineConfig (probes the network)."""
    cloud_cfg = getattr(cfg, "cloud", None)
    if cloud_cfg is None:
        return decide(local_gpu_info(), None, "local")
    mode = cloud_cfg.compute
    if mode == "local" or (mode == "auto" and not cloud_cfg.endpoint):
        # no endpoint configured: don't waste 2.5 s on a probe that cannot answer
        return decide(local_gpu_info(), None, "local" if mode == "local" else "auto",
                      cloud_cfg.prefer_cloud_margin_mb)
    health = probe_cloud(cloud_cfg.endpoint, cloud_cfg.token, cloud_cfg.probe_timeout_s)
    return decide(local_gpu_info(), health, mode, cloud_cfg.prefer_cloud_margin_mb)


# server-side helper (used by cloud_worker.py)
def check_bearer(header_value: str | None, token: str) -> bool:
    """Constant-time bearer check. Empty token on either side = auth disabled."""
    if not token:
        return True
    expected = f"Bearer {token}"
    return hmac.compare_digest((header_value or ""), expected)


__all__ = ["GpuInfo", "CloudHealth", "Decision", "WORKER_VERSION", "DEFAULT_MARGIN_MB",
           "local_gpu_info", "probe_cloud", "check_token", "decide", "resolve", "check_bearer"]
