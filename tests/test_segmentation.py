"""PersonMatte fallback: the camera preview's guard must never crash or shift.

v1.7 regression history:
* v1.4 — the 9x9 soften step used ``windows.dot(kernel.reshape(-1))`` which
  raised ``shapes (540, 960, 9, 9) and (81,) not aligned`` on EVERY frame when
  the webcam Frame had no matte and mediapipe was not installed. The camera
  preview never showed an image.
* v1.6 — the crash was fixed, but the fallback still painted a synthetic
  head+body ELLIPSE over the real camera feed; users reported "that synthetic
  shape around my display". The fallback is now a FULL-FRAME passthrough
  matte marked ``matte_source="passthrough"`` in ``Frame.meta`` — engines
  keep the camera image intact and no fake shape can ever appear.
"""

from pathlib import Path

import numpy as np

from morphcast.segmentation import MATTE_SOURCE, PersonMatte
from morphcast.stages import Frame


def _frame(w: int = 96, h: int = 54) -> Frame:
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 2] = 255  # solid frame, like a webcam grab
    return Frame(image=img)


def test_fallback_is_full_frame_passthrough():
    m = PersonMatte._fallback(54, 96)
    assert m.shape == (54, 96)
    assert float(m.min()) == 1.0 and float(m.max()) == 1.0


def test_fallback_has_no_synthetic_ellipse():
    # the old ellipse put a "person" at the head position and background at
    # the corner — a fake shape composited over the camera picture
    m = PersonMatte._fallback(270, 480)
    head_y, head_x = int(270 * 0.32), 240
    assert float(m[head_y, head_x]) == float(m[5, 5])   # uniform: no shape


def test_call_returns_passthrough_matte_without_mediapipe():
    pm = PersonMatte(96, 54)
    pm._failed = True                        # simulate mediapipe missing
    out = pm(_frame(), 0)
    assert out.matte is not None and out.matte.shape == (54, 96)
    assert float(out.matte.min()) == 1.0     # full passthrough, no ellipse
    assert out.meta[MATTE_SOURCE] == "passthrough"
    assert np.array_equal(out.image, _frame().image)   # image untouched


def test_call_never_raises_even_if_segmenter_explodes():
    pm = PersonMatte(96, 54)

    def _boom():
        raise RuntimeError("segmenter exploded")

    pm._load = _boom
    out = pm(_frame(), 0)
    assert out.matte is not None and out.matte.shape == (54, 96)
    assert out.meta[MATTE_SOURCE] == "passthrough"


def test_call_falls_back_to_full_matte_when_everything_fails():
    pm = PersonMatte(96, 54)
    pm._load = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    pm._fallback = lambda h, w: (_ for _ in ()).throw(ValueError("nope"))
    out = pm(_frame(), 0)
    assert out.matte is not None
    assert float(out.matte.min()) == 1.0     # the full-matte last resort


# ── v1.9.4: the downloader must survive a region-blocked Google host ────────
# Field report (v1.9.3): storage.googleapis.com never answered, so the 0.25 MB
# segmentation file stayed MISSING on every run and the status bar kept saying
# "clean camera passthrough" — while setup.bat kept hitting the same wall.
# The downloader now walks a source list (Google → Hugging Face → hf-mirror).

class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self, size):
        chunk, self._payload = self._payload[:size], self._payload[size:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_url_list_covers_google_and_mirrors():
    import urllib.parse

    from morphcast import segmentation as seg

    assert seg.SEG_MODEL_URLS[0].startswith("https://storage.googleapis.com/")
    hosts = [urllib.parse.urlsplit(u).netloc for u in seg.SEG_MODEL_URLS]
    assert "huggingface.co" in hosts
    assert "hf-mirror.com" in hosts
    assert all(u.endswith("/" + seg.SEG_MODEL_FILENAME) for u in seg.SEG_MODEL_URLS)


def test_env_override_prepends_custom_source(monkeypatch):
    from morphcast import segmentation as seg

    monkeypatch.setenv("MORPHCAST_SEG_MODEL_URL", "https://example.com/mine.tflite")
    urls = seg._seg_urls()
    assert urls[0] == "https://example.com/mine.tflite"
    assert urls[1] == seg.SEG_MODEL_URLS[0]
    monkeypatch.delenv("MORPHCAST_SEG_MODEL_URL")
    assert seg._seg_urls()[0] == seg.SEG_MODEL_URLS[0]


def test_ensure_segmenter_falls_back_to_next_mirror(monkeypatch, tmp_path):
    """Google host dead → the model must still land via the next source."""
    from morphcast import segmentation as seg

    monkeypatch.setattr(seg, "locate_segmenter", lambda: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("MORPHCAST_SEG_MODEL_URL", raising=False)

    tried: list[str] = []

    def fake_urlopen(req, timeout=None):
        tried.append(req.full_url)
        if "storage.googleapis.com" in req.full_url:
            raise OSError("network unreachable (region-blocked)")
        return _FakeResponse(b"\x00" * seg.SEG_MODEL_MIN_BYTES + b"ok")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    msgs: list[str] = []
    out = seg.ensure_segmenter(progress=msgs.append)
    assert out == tmp_path / ".morphcast" / "models" / seg.SEG_MODEL_FILENAME
    assert out.is_file() and out.stat().st_size >= seg.SEG_MODEL_MIN_BYTES
    assert tried[0].startswith("https://storage.googleapis.com/")
    assert len(tried) == 2                       # died on #1, landed on #2
    assert any("ready" in m for m in msgs)


def test_ensure_segmenter_reports_every_source_failing(monkeypatch, tmp_path):
    """All hosts down → None + a message that names every tried source."""
    from morphcast import segmentation as seg

    monkeypatch.setattr(seg, "locate_segmenter", lambda: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("MORPHCAST_SEG_MODEL_URL", raising=False)

    def dead_urlopen(req, timeout=None):
        raise OSError("unreachable")

    monkeypatch.setattr("urllib.request.urlopen", dead_urlopen)
    msgs: list[str] = []
    out = seg.ensure_segmenter(progress=msgs.append)
    assert out is None
    assert sum("trying" in m for m in msgs) == len(seg.SEG_MODEL_URLS)
    assert any("unavailable" in m and "MORPHCAST_SEG_MODEL" in m for m in msgs)
