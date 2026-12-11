"""Lucy Edit Dev engine — regression tests for the character-swap engine.

v1.8.1 pins the bug where morphcast/engines/lucy_edit.py shipped as a stub
(docstring + class constants only): ``build_engine("lucy-edit", cfg)`` raised
TypeError at construction, so Start never fired the Lucy/Rival RT models and
the identity layer of rival-rt died silently. Everything here runs WITHOUT
torch or diffusers — the render job is exercised through the testable seams
(``_store_clip``, monkeypatched ``_start_render``) instead of a real GPU pipe.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from morphcast.config import EngineConfig
from morphcast.engines import build_engine
from morphcast.engines.lucy_edit import LucyEditEngine
from morphcast.stages import Frame

W, H = 96, 54   # tiny frame size; the engine resizes to 832x480 internally


def make_frame(matte_value: float | np.ndarray | None = None) -> Frame:
    image = np.zeros((H, W, 3), dtype=np.uint8)
    image[..., 0] = 40                      # recognisable "camera" pixels
    matte: np.ndarray | None = None
    if matte_value is not None:
        matte = (np.full((H, W), matte_value, dtype=np.float32)
                 if isinstance(matte_value, (int, float))
                 else matte_value.astype(np.float32))
    return Frame(image=image, matte=matte)


def quiet_engine(**kwargs) -> LucyEditEngine:
    """Engine with the background render suppressed (no torch in tests)."""
    engine = LucyEditEngine(width=W, height=H, on_status=lambda m: None, **kwargs)
    engine._start_render = lambda prompt: None       # type: ignore[method-assign]
    return engine


def force_official_mirror(monkeypatch):
    """The shipped hf_mirror.json points at the publisher's account; tests
    that pin OFFICIAL ids/cache names force official-only resolution."""
    import morphcast.model_source as ms

    monkeypatch.setattr(ms, "_CLI_OWNER", "")      # force official-only
    monkeypatch.setattr(ms, "_CACHE", None)


# ── construction: the v1.8.0 stub crashed exactly here ──────────────────────
def test_constructor_matches_registry_kwargs(monkeypatch):
    """Exactly the kwargs engines/__init__.py build_engine('lucy-edit') passes,
    plus the on_status kwarg rival_rt.py adds — must not raise."""
    force_official_mirror(monkeypatch)
    engine = LucyEditEngine(
        model_id="",
        quantization="gguf",
        gguf_path="",
        low_vram=True,
        width=min(W, 832), height=480,
        num_frames=81,
        guidance_scale=5.0,
        refresh_seconds=8.0,
        fps=30,
        on_status=lambda m: None,
    )
    assert engine.num_frames == 81
    assert engine.quantization == "gguf"
    assert engine.model_id == "decart-ai/Lucy-Edit-1.1-Dev"


def test_default_construction_no_args():
    engine = LucyEditEngine()
    assert engine.name == "lucy-edit"
    assert engine._pipe is None
    assert engine.fps == 30


def test_build_engine_constructs_lucy_edit():
    engine = build_engine("lucy-edit", EngineConfig())
    assert isinstance(engine, LucyEditEngine)


def test_num_frames_snaps_to_wan_constraint():
    # Wan's VAE needs num_frames = 4k + 1
    assert LucyEditEngine(num_frames=81).num_frames == 81
    assert LucyEditEngine(num_frames=80).num_frames == 77
    assert LucyEditEngine(num_frames=3).num_frames == 5


# ── live loop behaviour ──────────────────────────────────────────────────────
def test_identity_look_passes_camera_through():
    engine = quiet_engine()
    frame = make_frame()
    out = engine.transform(frame, "original", 0.55)
    assert np.array_equal(out.image, frame.image)


def test_falls_back_until_first_clip_is_ready():
    engine = quiet_engine()
    frame = make_frame(matte_value=1.0)
    out = engine.transform(frame, "neon-ronin", 0.55)   # no pipe, no clip yet
    assert out.image.shape == frame.image.shape
    assert "clip_frame" not in out.meta
    assert len(engine._ring) == 1                       # the edit input is buffered
    assert engine.stats()["loaded"] is False


def test_clip_playback_composites_over_matte():
    engine = quiet_engine()
    engine._pipe = object()                             # pretend the pipe loaded
    edit = np.full((LucyEditEngine.RENDER_HEIGHT, LucyEditEngine.RENDER_WIDTH, 3),
                   200, dtype=np.uint8)
    engine._store_clip([edit], "neon-ronin")
    matte = np.zeros((H, W), dtype=np.float32)
    matte[:, W // 2:] = 1.0                             # person on the right half
    frame = make_frame(matte)
    out = engine.transform(frame, "neon-ronin", 0.55)

    assert out.meta.get("engine") == "lucy-edit"
    assert out.meta.get("clip_frame") == 0
    assert np.all(out.image[:, W // 2:] == 200)         # person wears the edit
    assert np.all(out.image[:, :W // 2, 0] == 40)       # background stays live
    assert np.all(out.image[:, :W // 2, 1:] == 0)


def test_environment_look_replaces_whole_frame():
    engine = quiet_engine()
    engine._pipe = object()
    edit = np.full((LucyEditEngine.RENDER_HEIGHT, LucyEditEngine.RENDER_WIDTH, 3),
                   7, dtype=np.uint8)
    engine._store_clip([edit], "nebula")
    out = engine.transform(make_frame(matte_value=0.0), "nebula", 0.55)
    assert np.all(out.image == 7)                       # the edit IS the world


def test_playback_loops_forever():
    engine = quiet_engine()
    engine._pipe = object()
    edit = np.zeros((LucyEditEngine.RENDER_HEIGHT, LucyEditEngine.RENDER_WIDTH, 3),
                    dtype=np.uint8)
    engine._store_clip([edit, edit, edit], "golden-idol")
    frame = make_frame(matte_value=1.0)
    for _ in range(90):                                 # > 1 clip length at 16 fps / 30 fps
        out = engine.transform(frame, "golden-idol", 0.55)
        assert 0 <= out.meta["clip_frame"] < 3


def test_cycle_pads_short_ring_to_exact_length():
    engine = quiet_engine()
    frames = [np.zeros((LucyEditEngine.RENDER_HEIGHT, LucyEditEngine.RENDER_WIDTH, 3),
                       dtype=np.uint8) for _ in range(5)]
    cycled = engine._cycle(frames)
    assert len(cycled) == engine.num_frames
    long_ring = frames * 30
    assert len(engine._cycle(long_ring)) == engine.num_frames


def test_stats_reports_state():
    engine = quiet_engine()
    stats = engine.stats()
    assert stats["engine"] == "lucy-edit"
    assert stats["rendering"] is False
    assert stats["clip_frames"] == 0


# ── GGUF resolution ─────────────────────────────────────────────────────────
def test_gguf_missing_error_names_the_fix(monkeypatch):
    import morphcast.model_source as ms

    monkeypatch.setattr(ms, "find_cached_gguf", lambda *a, **k: None)
    engine = quiet_engine(quantization="gguf")
    with pytest.raises(ValueError, match="setup.bat"):
        engine._resolve_gguf()


def test_gguf_cached_file_is_used(monkeypatch, tmp_path):
    import morphcast.model_source as ms

    fake = tmp_path / "Lucy-Edit-Dev-Q4_K.gguf"
    fake.write_bytes(b"x" * 1000)
    monkeypatch.setattr(ms, "find_cached_gguf", lambda *a, **k: fake)
    engine = quiet_engine(quantization="gguf")
    assert engine._resolve_gguf() == fake


def test_gguf_explicit_path_must_exist():
    engine = quiet_engine(quantization="gguf", gguf_path="/no/such/file.gguf")
    with pytest.raises(ValueError, match="does not exist"):
        engine._resolve_gguf()


# ── fp16-repo-on-disk probe (prevents surprise 34 GB hub downloads) ─────────
def test_repo_on_disk_false_without_cache(monkeypatch, tmp_path):
    import morphcast.model_source as ms

    force_official_mirror(monkeypatch)
    monkeypatch.setattr(ms, "hub_cache_dir", lambda: tmp_path)
    assert LucyEditEngine()._repo_on_disk() is False


def test_repo_on_disk_true_with_cached_weights(monkeypatch, tmp_path):
    import morphcast.model_source as ms

    force_official_mirror(monkeypatch)
    snap = tmp_path / "models--decart-ai--Lucy-Edit-1.1-Dev" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "transformer.safetensors").write_bytes(b"\0" * 50_000_001)
    monkeypatch.setattr(ms, "hub_cache_dir", lambda: tmp_path)
    assert LucyEditEngine()._repo_on_disk() is True


# ── fp8 needs torchao: honest error instead of an ImportError crash ─────────
def test_fp8_without_torchao_names_the_dependency(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "torchao.quantization":
            raise ImportError("No module named 'torchao'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    engine = quiet_engine(quantization="fp8")
    with pytest.raises(RuntimeError, match="torchao"):
        engine._fp8_config()


def test_refresh_timer_does_not_render_while_identity(monkeypatch):
    """The original look must never spawn render jobs (GPU minutes for nothing)."""
    engine = LucyEditEngine(width=W, height=H, on_status=lambda m: None)
    calls = []
    engine._start_render = lambda prompt: calls.append(prompt)   # type: ignore[method-assign]
    frame = make_frame()
    for _ in range(3):
        engine.transform(frame, "original", 0.55)
    assert calls == []
    # an active look triggers exactly once even when called repeatedly
    engine._pipe = object()
    engine._last_render = time.monotonic() - engine.refresh_seconds - 1
    for _ in range(3):
        engine.transform(frame, "street-hoodie", 0.55)
    assert calls == ["street-hoodie"]


# ── GUI readiness: lucy-edit fires on Start with EITHER bundle on disk ──────
class _Entry:
    def __init__(self, repo):
        self.repo = repo

    def patterns(self, quant):
        return None


def _stub_dl_module(monkeypatch, states: dict):
    """A download-models stand-in: states maps repo id -> {'state': ...}."""
    import morphcast.gui as gui

    class _Mod:
        ENGINE_TO_KEYS = {"lucy-edit": ["lucy-gguf", "lucy"]}
        ENTRIES = {
            "lucy": _Entry("decart-ai/Lucy-Edit-1.1-Dev"),
            "lucy-gguf": _Entry("befox/Lucy-Edit-Dev-GGUF"),
        }

        @staticmethod
        def repo_state(repo, patterns, root):
            return states.get(repo, {"state": "MISSING", "gb": 0.0})

    monkeypatch.setattr(gui, "_dl_module", lambda: _Mod)


def test_weights_ready_with_gguf_bundle_only(monkeypatch):
    """GGUF on disk, fp16 missing → READY. This is the 'Start fires Lucy'
    fix: the old AND logic demanded the 34 GB fp16 repo too and auto-load
    never fired on GGUF-only installs."""
    import morphcast.gui as gui

    _stub_dl_module(monkeypatch, {"befox/Lucy-Edit-Dev-GGUF": {"state": "FOUND", "gb": 2.9}})
    window = gui.MainWindow.__new__(gui.MainWindow)   # no Qt: only the helper runs
    assert window.weights_ready("lucy-edit") is True


def test_weights_ready_neither_bundle(monkeypatch):
    import morphcast.gui as gui

    _stub_dl_module(monkeypatch, {})
    window = gui.MainWindow.__new__(gui.MainWindow)
    assert window.weights_ready("lucy-edit") is False


def test_weights_ready_with_fp16_bundle_only(monkeypatch):
    import morphcast.gui as gui

    _stub_dl_module(monkeypatch, {"decart-ai/Lucy-Edit-1.1-Dev": {"state": "FOUND", "gb": 34.2}})
    window = gui.MainWindow.__new__(gui.MainWindow)
    assert window.weights_ready("lucy-edit") is True


def test_weights_hint_marks_the_enough_bundle(monkeypatch):
    import morphcast.gui as gui

    _stub_dl_module(monkeypatch, {"befox/Lucy-Edit-Dev-GGUF": {"state": "FOUND", "gb": 2.9}})
    hint = gui.weights_hint("lucy-edit")
    assert "enough on its own" in hint
    assert "lucy MISSING" in hint          # the fp16 bundle is still shown honestly


def test_weights_hint_names_the_fix_when_both_missing(monkeypatch):
    import morphcast.gui as gui

    _stub_dl_module(monkeypatch, {})
    hint = gui.weights_hint("lucy-edit")
    assert "setup.bat" in hint and "Either bundle works" in hint
