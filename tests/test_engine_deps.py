"""Engine dependency stack — regression tests for the v1.9.2 no-swap fix.

v1.9.1 field report: every weight sat FOUND on disk (lucy-gguf 3.4 GB,
sd-turbo 2.6 GB, …) yet Load model failed with "LucyEditPipeline needs a
recent diffusers", so the identity layer never came up and the OUTPUT
panel showed the raw camera — "still no swap of character". Two causes
pinned here:

1. requirements.txt shipped the GPU section COMMENTED OUT, so setup.bat
   never installed diffusers at all; LucyEditPipeline first shipped in
   diffusers 0.38.
2. The engine's ImportError text told users to hand-run pip instead of
   pointing at setup.bat — the one command that fixes it without touching
   the weights.

Everything runs WITHOUT torch or diffusers: the import failure is
simulated by monkeypatching the import seam, the installer checks are
plain text asserts.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from morphcast.config import EngineConfig
from morphcast.engines.lucy_edit import LucyEditEngine

REPO = Path(__file__).resolve().parent.parent


def _requirements_lines() -> list[str]:
    text = (REPO / "requirements.txt").read_text(encoding="utf-8")
    # only real requirement lines: no comments, no blanks
    return [ln.strip() for ln in text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def force_official_mirror(monkeypatch):
    """The shipped hf_mirror.json points at the publisher's account; tests
    that construct engines force official-only resolution."""
    import morphcast.model_source as ms

    monkeypatch.setattr(ms, "_CLI_OWNER", "")
    monkeypatch.setattr(ms, "_CACHE", None)


# ── 1. requirements.txt must actually install the engine stack ───────────────
def test_requirements_pin_diffusers_038():
    """THE bug: v1.9.1 shipped `# diffusers>=0.36` — commented out — while
    lucy_edit.py needs LucyEditPipeline, which first shipped in 0.38."""
    pins = [ln for ln in _requirements_lines() if ln.startswith("diffusers")]
    assert pins, "requirements.txt must install diffusers (it shipped commented out in v1.9.1)"
    assert any(">=0.38" in ln for ln in pins), \
        f"diffusers pin must be >=0.38 (Lucy integration), got: {pins}"


@pytest.mark.parametrize("package", ["transformers", "accelerate", "sentencepiece", "gguf"])
def test_requirements_gpu_stack_complete(package):
    """The load path imports each of these; any one missing breaks Load model
    (transformers → umt5-xxl, accelerate → cpu offload, sentencepiece → T5
    tokenizer, gguf → quantised DiT)."""
    assert any(ln.startswith(package) for ln in _requirements_lines()), \
        f"requirements.txt must install {package}"


# ── 2. the ImportError must point at setup.bat, not a raw pip hint ───────────
def test_lucy_import_error_points_at_setup(monkeypatch):
    """Old diffusers (or none): engine.load() raises a RuntimeError whose
    text tells the user to re-run setup.bat — which upgrades diffusers in
    place and never re-downloads the weights."""
    force_official_mirror(monkeypatch)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

    def _missing():
        raise ImportError("cannot import name 'LucyEditPipeline' from 'diffusers'")

    monkeypatch.setattr(LucyEditEngine, "_import_pipeline_class",
                        staticmethod(_missing))
    engine = LucyEditEngine(model_id="", quantization="gguf",
                            width=96, height=54, on_status=lambda m: None)
    with pytest.raises(RuntimeError) as excinfo:
        engine.load()
    msg = str(excinfo.value)
    assert "setup.bat" in msg, "must point at the one-command fix"
    assert "0.38" in msg, "must name the first good diffusers release"
    assert "re-download" in msg, "must promise the weights stay on disk"


def test_lucy_import_error_fires_before_any_status_or_io(monkeypatch):
    """The check must run before 'loading …' is announced or any GGUF path
    is resolved — a stale diffusers is detected with zero side effects."""
    force_official_mirror(monkeypatch)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))

    def _missing():
        raise ImportError("no LucyEditPipeline")

    monkeypatch.setattr(LucyEditEngine, "_import_pipeline_class",
                        staticmethod(_missing))
    seen: list[str] = []
    engine = LucyEditEngine(model_id="", quantization="gguf",
                            width=96, height=54, on_status=seen.append)
    with pytest.raises(RuntimeError):
        engine.load()
    assert seen == [], "no status messages may fire before the diffusers check"


# ── 3. installers must verify the stack (the self-heal path) ────────────────
@pytest.mark.parametrize("installer", ["setup.bat", "setup.sh"])
def test_installers_verify_engine_libraries(installer):
    """Both installers gained a 3b/6 probe: import diffusers/transformers/
    accelerate, and upgrade when LucyEditPipeline is missing. If this test
    fails, the v1.9.2 self-heal regressed out of the installer."""
    text = (REPO / installer).read_text(encoding="utf-8", errors="replace")
    assert "verifying diffusion-engine libraries" in text
    assert "from diffusers import LucyEditPipeline" in text
    assert "diffusers>=0.38" in text
    assert "NOT re-downloaded" in text, "installer must promise weights stay put"


# ── 4. camera enumeration must stay quiet (launch-log spam) ──────────────
def test_capture_silence_helper_is_safe_without_cv2():
    """_silent_opencv() must no-op cleanly when cv2 is absent and restore
    the previous log level when it is present."""
    from morphcast.capture import _silent_opencv

    with _silent_opencv():   # must never raise, with or without cv2
        pass


def test_camera_opens_uses_silence_wrapper():
    """The enumeration hotspot wraps its probes — guard against the wrapper
    being dropped from camera_opens again."""
    import inspect

    from morphcast import capture

    src = inspect.getsource(capture.camera_opens)
    assert "_silent_opencv" in src
