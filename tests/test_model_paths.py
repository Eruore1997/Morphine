"""In-app model folder: relocation, adoption of the old cache, rollback, prune.

All tests force the bootstrap (startup(force=True)) — the plain import-time
call is a no-op under pytest by design. Every test pins HOME and
MORPHCAST_MODELS_DIR into tmp_path so nothing real is ever touched.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphcast import model_paths as mp


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    """Point HOME and the weights home at tmp; strip every HF variable.

    startup()/adopt_and_relocate() mutate os.environ directly, which
    monkeypatch cannot undo — so snapshot the environ and restore it after.
    """
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("MORPHCAST_MODELS_DIR", str(tmp_path / "app" / "models"))
    monkeypatch.delenv("MORPHCAST_NO_RELOCATE", raising=False)
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME",
                "TRANSFORMERS_CACHE", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def _seed_legacy(home: Path, repo_dir: str = "models--stabilityai--sd-turbo") -> Path:
    snap = home / ".cache" / "huggingface" / "hub" / repo_dir / "snapshots" / "abc"
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "weights.safetensors").write_bytes(b"0" * 1_000)
    return snap


# ── relocation + adoption ─────────────────────────────────────────────────

def test_startup_moves_old_cache_into_app_folder(monkeypatch, tmp_path):
    home = tmp_path / "home"
    _seed_legacy(home)
    new = mp.hub_cache_dir()

    mp.startup(force=True)

    assert os.environ["HF_HUB_CACHE"] == str(new)
    assert os.environ["HUGGINGFACE_HUB_CACHE"] == str(new)
    assert os.environ["TRANSFORMERS_CACHE"] == str(new)
    assert (new / "models--stabilityai--sd-turbo" / "snapshots" / "abc"
            / "weights.safetensors").is_file()
    assert not (home / ".cache" / "huggingface" / "hub"
                / "models--stabilityai--sd-turbo").exists()


def test_startup_sets_env_even_with_nothing_to_adopt():
    mp.startup(force=True)
    assert os.environ["HF_HUB_CACHE"] == str(mp.hub_cache_dir())


def test_startup_respects_pinned_hf_env(monkeypatch, tmp_path):
    home = tmp_path / "home"
    _seed_legacy(home)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "pinned"))

    mp.startup(force=True)

    assert "HF_HUB_CACHE" not in os.environ       # nothing overridden
    assert (home / ".cache" / "huggingface" / "hub"
            / "models--stabilityai--sd-turbo").exists()   # nothing moved


def test_startup_disabled_by_env(monkeypatch, tmp_path):
    home = tmp_path / "home"
    _seed_legacy(home)
    monkeypatch.setenv("MORPHCAST_NO_RELOCATE", "1")

    mp.startup(force=True)

    assert "HF_HUB_CACHE" not in os.environ
    assert (home / ".cache" / "huggingface" / "hub"
            / "models--stabilityai--sd-turbo").exists()


def test_failed_adoption_falls_back_to_legacy(monkeypatch, tmp_path):
    """Disk full on the target drive: nothing may turn invisible — the old
    cache stays complete and the env keeps pointing at the old location."""
    home = tmp_path / "home"
    _seed_legacy(home, "models--aaa--one")
    _seed_legacy(home, "models--bbb--two")
    new = mp.hub_cache_dir()
    real_move = shutil.move

    def fake_move(src, dst, **kwargs):
        if "bbb--two" in str(dst):
            raise OSError("No space left on device")
        return real_move(src, dst, **kwargs)

    monkeypatch.setattr(mp.shutil, "move", fake_move)

    mp.startup(force=True)

    assert "HF_HUB_CACHE" not in os.environ       # stayed on the old location
    assert (home / ".cache" / "huggingface" / "hub" / "models--aaa--one").exists()
    assert (home / ".cache" / "huggingface" / "hub" / "models--bbb--two").exists()
    assert not any(new.glob("models--*"))         # rollback left nothing behind


def test_adopt_and_relocate_manual(monkeypatch, tmp_path, capsys):
    home = tmp_path / "home"
    _seed_legacy(home)

    moved = mp.adopt_and_relocate()

    assert moved == 1
    assert os.environ["HF_HUB_CACHE"] == str(mp.hub_cache_dir())
    assert "moving models--stabilityai--sd-turbo" in capsys.readouterr().out


def test_adopt_respects_pinned_env(monkeypatch, tmp_path):
    home = tmp_path / "home"
    _seed_legacy(home)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "pinned" / "hub"))

    assert mp.adopt_and_relocate() == 0
    assert (home / ".cache" / "huggingface" / "hub"
            / "models--stabilityai--sd-turbo").exists()


# ── prune ──────────────────────────────────────────────────────────────────

def test_prune_incomplete_deletes_only_partials(tmp_path):
    root = tmp_path / "hub"
    blobs = root / "models--a--b" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "deadbeef.incomplete").write_bytes(b"0" * 3_000_000)
    keep = root / "models--a--b" / "snapshots" / "abc" / "weights.safetensors"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b"0" * 1_000)

    count, gb = mp.prune_incomplete(root)

    assert count == 1
    assert abs(gb - 3_000_000 / 1e9) < 0.0001
    assert not (blobs / "deadbeef.incomplete").exists()
    assert keep.is_file()


def test_prune_incomplete_on_missing_root_is_noop(tmp_path):
    assert mp.prune_incomplete(tmp_path / "does-not-exist") == (0, 0.0)


def test_default_legacy_cache_ignores_our_env(monkeypatch, tmp_path):
    """After relocation the process env points at the app folder — the legacy
    helper must still find the real old cache location."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "app" / "models" / "hf"))
    expected = Path(os.environ["HOME"]) / ".cache" / "huggingface" / "hub"
    assert mp.default_legacy_cache() == expected
