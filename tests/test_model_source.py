"""Mirror resolution + model-source plumbing — all offline, no network.

Covers:
  - model_source: env/json/cli precedence, same-name mapping, exact overrides,
    custom model_id passthrough
  - engines: every default model id resolves through the mirror; local paths
    pass through untouched
  - download_models: ENTRIES map under an owner; mirror dry-run mentions the
    mirror source; --no-mirror forces official
  - publish_models: staged-folder discovery, target naming, snapshot picker
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from morphcast import model_source as ms


@pytest.fixture(autouse=True)
def _reset(tmp_path, monkeypatch):
    """Fresh, empty mirror config + empty HF cache for every test.

    Pinning HF_HUB_CACHE keeps the mirror-resolution tests hermetic even on
    machines that already have weights in the default cache (where
    official_weights_cached() would legitimately pin the official ids).
    """
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "")
    monkeypatch.setattr(ms, "_CLI_OWNER", None)
    monkeypatch.setattr(ms, "_CACHE", None)
    monkeypatch.setattr(ms, "config_paths", lambda: [tmp_path / "hf_mirror.json"])
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub-cache"))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    yield


def write_json(tmp_path, data: dict) -> None:
    (tmp_path / "hf_mirror.json").write_text(json.dumps(data), encoding="utf-8")


# ── model_source ──────────────────────────────────────────────────────

def test_no_config_is_official(tmp_path):
    assert ms.mirror_repo_for("stabilityai/sd-turbo") is None
    assert ms.mirror_model_id(None, "stabilityai/sd-turbo") == "stabilityai/sd-turbo"
    assert "off" in ms.describe_mirror()


def test_env_owner_maps_same_name(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    assert ms.mirror_repo_for("stabilityai/sd-turbo") == "alice/sd-turbo"
    assert ms.mirror_repo_for("decart-ai/Lucy-Edit-1.1-Dev") == "alice/Lucy-Edit-1.1-Dev"
    assert ms.mirror_model_id(None, "stabilityai/sd-turbo") == "alice/sd-turbo"
    assert "env" in ms.describe_mirror()


def test_custom_model_id_passes_through(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    assert ms.mirror_model_id("./models/stabilityai__sd-turbo", "stabilityai/sd-turbo") \
        == "./models/stabilityai__sd-turbo"
    assert ms.mirror_model_id("someone-else/my-finetune", "stabilityai/sd-turbo") \
        == "someone-else/my-finetune"


def test_json_owner_and_exact_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("MORPHCAST_HF_MIRROR_OWNER", raising=False)
    write_json(tmp_path, {"owner": "bob",
                          "repos": {"stabilityai/sd-turbo": "bob/my-turbo-fp16"}})
    assert ms.mirror_repo_for("stabilityai/sd-turbo") == "bob/my-turbo-fp16"
    assert ms.mirror_repo_for("Qwen/Qwen-Image-Edit-2509") == "bob/Qwen-Image-Edit-2509"
    assert "hf_mirror.json" in ms.describe_mirror()


def test_env_owner_beats_json_owner(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    write_json(tmp_path, {"owner": "bob"})
    assert ms.mirror_repo_for("stabilityai/sd-turbo") == "alice/sd-turbo"


def test_cli_override_beats_everything(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    write_json(tmp_path, {"owner": "bob"})
    ms.cli_override("carol")
    assert ms.mirror_repo_for("stabilityai/sd-turbo") == "carol/sd-turbo"
    ms.cli_override("")          # force official-only
    assert ms.mirror_repo_for("stabilityai/sd-turbo") is None


# ── engines ───────────────────────────────────────────────────────────

def test_engines_resolve_through_mirror(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "dave")
    monkeypatch.setattr(ms, "_CACHE", None)
    from morphcast.engines.ltx_engine import LTXEngine
    from morphcast.engines.lucy_edit import LucyEditEngine
    from morphcast.engines.qwen_edit import QwenEditEngine
    from morphcast.engines.streamdiffusion_engine import StreamDiffusionEngine

    assert StreamDiffusionEngine().model_id == "dave/sd-turbo"
    assert LucyEditEngine().model_id == "dave/Lucy-Edit-1.1-Dev"
    assert QwenEditEngine().model_id == "dave/Qwen-Image-Edit-2509"
    assert LTXEngine().model_id == "dave/LTX-Video"


def test_engines_keep_local_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "dave")
    monkeypatch.setattr(ms, "_CACHE", None)
    from morphcast.engines.streamdiffusion_engine import StreamDiffusionEngine

    assert StreamDiffusionEngine(model_id="./weights/sd").model_id == "./weights/sd"


def test_rival_rt_fluid_layer_resolves(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "dave")
    monkeypatch.setattr(ms, "_CACHE", None)
    from morphcast.config import EngineConfig
    from morphcast.engines import build_engine

    cfg = EngineConfig(engine="streamdiffusion")
    engine = build_engine("streamdiffusion", cfg)
    assert engine.model_id == "dave/sd-turbo"


# ── download_models ───────────────────────────────────────────────────

def load_dl():
    path = ROOT / "scripts" / "download_models.py"
    spec = importlib.util.spec_from_file_location("mc_dl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_entry_repos_map_under_owner(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    mod = load_dl()
    for key, entry in mod.ENTRIES.items():
        assert ms.mirror_repo_for(entry.repo) == f"alice/{entry.repo.rsplit('/', 1)[-1]}", key


def test_downloader_dry_run_uses_mirror(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    mod = load_dl()
    assert mod.main(["--tier", "realtime", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "owner=alice" in out


def test_downloader_no_mirror_forces_official(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    mod = load_dl()
    assert mod.main(["--tier", "realtime", "--dry-run", "--no-mirror"]) == 0
    assert "official Hugging Face repos" in capsys.readouterr().out


# ── publish_models ────────────────────────────────────────────────────

def load_pub():
    path = ROOT / "scripts" / "publish_models.py"
    spec = importlib.util.spec_from_file_location("mc_pub", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_publish_finds_staged_folder_and_names_target(tmp_path):
    mod, pub = load_dl(), load_pub()
    stage = tmp_path / "stage"
    staged = stage / "stabilityai__sd-turbo"
    staged.mkdir(parents=True)
    (staged / "model_index.json").write_text("{}")
    entry = mod.ENTRIES["sd-turbo"]
    found = pub.find_local_copy(entry, stage, tmp_path / "empty-cache")
    assert found == staged
    assert pub.target_repo(entry, "alice") == "alice/sd-turbo"


def test_publish_newest_snapshot_wins(tmp_path):
    pub = load_pub()
    snaps = tmp_path / "snapshots"
    old, new = snaps / "aaa", snaps / "bbb"
    old.mkdir(parents=True)
    (old / "a.bin").write_text("x")
    new.mkdir(parents=True)
    (new / "b.bin").write_text("y")
    time.sleep(0.02)
    (new / "b.bin").touch()
    assert pub.newest_snapshot(snaps) == new


# ── GGUF auto-locate (find_cached_gguf) ───────────────────────────────

def _mk_gguf(cache: Path, repo_dir: str, name: str, mb: int = 60) -> Path:
    snap = cache / repo_dir / "snapshots" / "abc123"
    snap.mkdir(parents=True, exist_ok=True)
    f = snap / name
    f.write_bytes(b"0" * (mb * 1_000_000))
    return f


def test_find_cached_gguf_prefers_requested_quant(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    _mk_gguf(tmp_path, "models--QuantStack--Qwen-Image-Edit-2509-GGUF",
             "Qwen-Image-Edit-2509-Q4_K_M.gguf")
    want = _mk_gguf(tmp_path, "models--QuantStack--Qwen-Image-Edit-2509-GGUF",
                    "Qwen-Image-Edit-2509-Q5_0.gguf", mb=80)
    assert ms.find_cached_gguf("Qwen-Image-Edit", "Q5_0") == want


def test_find_cached_gguf_falls_back_to_largest(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    _mk_gguf(tmp_path, "models--befox--Lucy-Edit-Dev-GGUF",
             "Lucy-Edit-Dev-Q4_K.gguf", mb=60)
    big = _mk_gguf(tmp_path, "models--befox--Lucy-Edit-Dev-GGUF",
                   "Lucy-Edit-Dev-Q5_0.gguf", mb=90)
    assert ms.find_cached_gguf("Lucy-Edit", "Q8_0") == big


def test_find_cached_gguf_none_when_nothing_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert ms.find_cached_gguf("Qwen-Image-Edit", "Q4_K_M") is None


def test_find_cached_gguf_ignores_stubs_and_other_families(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    _mk_gguf(tmp_path, "models--QuantStack--Qwen-Image-Edit-2509-GGUF",
             "metadata.gguf", mb=1)                      # too small → ignored
    _mk_gguf(tmp_path, "models--befox--Lucy-Edit-Dev-GGUF",
             "Lucy-Edit-Dev-Q4_K.gguf")                  # different family
    assert ms.find_cached_gguf("Qwen-Image-Edit", "Q4_K_M") is None


def test_find_cached_gguf_missing_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "does-not-exist"))
    assert ms.find_cached_gguf("Lucy-Edit") is None


# ── official-cache guard: never re-download what is already on disk ───────

def test_mirror_model_id_keeps_cached_official(monkeypatch, tmp_path):
    """Weights for the OFFICIAL repo already cached -> the engine keeps the
    official id; remapping to the mirror would start a full second download
    (the v1.9.0 out-of-space bug)."""
    snap = (Path(os.environ["HF_HUB_CACHE"]) / "models--stabilityai--sd-turbo"
            / "snapshots" / "abc123")
    snap.mkdir(parents=True)
    (snap / "diffusion_pytorch_model.fp16.safetensors").write_bytes(b"0" * 2_000_000)
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    assert ms.official_weights_cached("stabilityai/sd-turbo")
    assert ms.mirror_model_id(None, "stabilityai/sd-turbo") == "stabilityai/sd-turbo"
    # the downloader mapping itself still points at the mirror
    assert ms.mirror_repo_for("stabilityai/sd-turbo") == "alice/sd-turbo"


def test_stub_or_missing_cache_still_uses_mirror(monkeypatch, tmp_path):
    snap = (Path(os.environ["HF_HUB_CACHE"]) / "models--stabilityai--sd-turbo"
            / "snapshots" / "abc123")
    snap.mkdir(parents=True)
    (snap / "README.md").write_bytes(b"0" * 100)      # stub, not weights
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    assert not ms.official_weights_cached("stabilityai/sd-turbo")
    assert ms.mirror_model_id(None, "stabilityai/sd-turbo") == "alice/sd-turbo"


# ── downloader: skip-if-complete + resume-in-place + prune ───────────────

def _fake_hf_hub(monkeypatch, calls):
    """Replace huggingface_hub.snapshot_download with a recorder."""
    import types

    fake = types.ModuleType("huggingface_hub")

    def fake_download(**kwargs):
        calls.append(kwargs)

    fake.snapshot_download = fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)


def _seed_cache(cache: Path, repo_dir: str, name: str, mb: int) -> Path:
    snap = cache / repo_dir / "snapshots" / "abc123"
    snap.mkdir(parents=True, exist_ok=True)
    f = snap / name
    f.write_bytes(b"0" * (mb * 1_000_000))
    return f


def test_downloader_skips_finished_official_download(monkeypatch, tmp_path, capsys):
    """The v1.9.0 bug: a finished OFFICIAL download was fetched AGAIN under
    the mirror name. Now a complete copy means zero network calls."""
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    mod = load_dl()
    monkeypatch.setattr(mod, "ensure_segmenter_weights", lambda: True)
    calls: list[dict] = []
    _fake_hf_hub(monkeypatch, calls)
    _seed_cache(Path(os.environ["HF_HUB_CACHE"]), "models--stabilityai--sd-turbo",
                "model_index.json", mb=2)

    assert mod.main(["--tier", "realtime"]) == 0

    assert calls == []                              # nothing fetched at all
    assert "already on disk" in capsys.readouterr().out


def test_downloader_skips_finished_mirror_download(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    mod = load_dl()
    monkeypatch.setattr(mod, "ensure_segmenter_weights", lambda: True)
    calls: list[dict] = []
    _fake_hf_hub(monkeypatch, calls)
    _seed_cache(Path(os.environ["HF_HUB_CACHE"]), "models--alice--sd-turbo",
                "model_index.json", mb=2)

    assert mod.main(["--tier", "realtime"]) == 0
    assert calls == []


def test_downloader_resumes_mirror_copy_in_place(monkeypatch, tmp_path, capsys):
    """A partial download under the mirror name continues there — it must not
    fork a second copy under the official name."""
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    mod = load_dl()
    monkeypatch.setattr(mod, "ensure_segmenter_weights", lambda: True)
    calls: list[dict] = []
    _fake_hf_hub(monkeypatch, calls)
    _seed_cache(Path(os.environ["HF_HUB_CACHE"]), "models--alice--sd-turbo",
                "model_index.json", mb=0)     # stub only -> not FOUND

    assert mod.main(["--tier", "realtime"]) == 0

    assert calls[0]["repo_id"] == "alice/sd-turbo"
    assert "continuing the existing download" in capsys.readouterr().out


def test_downloader_resumes_official_copy_despite_mirror(monkeypatch, tmp_path):
    monkeypatch.setenv("MORPHCAST_HF_MIRROR_OWNER", "alice")
    monkeypatch.setattr(ms, "_CACHE", None)
    mod = load_dl()
    monkeypatch.setattr(mod, "ensure_segmenter_weights", lambda: True)
    calls: list[dict] = []
    _fake_hf_hub(monkeypatch, calls)
    _seed_cache(Path(os.environ["HF_HUB_CACHE"]), "models--stabilityai--sd-turbo",
                "model_index.json", mb=0)

    assert mod.main(["--tier", "realtime"]) == 0
    assert calls[0]["repo_id"] == "stabilityai/sd-turbo"


def test_downloader_prune_deletes_incomplete_blobs(monkeypatch, tmp_path, capsys):
    mod = load_dl()
    cache = Path(os.environ["HF_HUB_CACHE"])
    blobs = cache / "models--stabilityai--sd-turbo" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "deadbeef.incomplete").write_bytes(b"0" * 5_000_000)
    keep = _seed_cache(cache, "models--stabilityai--sd-turbo",
                       "model_index.json", mb=1)

    assert mod.main(["--prune"]) == 0

    out = capsys.readouterr().out
    assert not (blobs / "deadbeef.incomplete").exists()
    assert keep.is_file()
    assert f"{5_000_000 / 1e9:.2f} GB freed" in out


def test_status_mentions_legacy_cache(monkeypatch, tmp_path, capsys):
    """Weights still sitting in the old user-profile cache are reported, with
    the --adopt / --prune way out."""
    mod = load_dl()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    _seed_cache(tmp_path / "home" / ".cache" / "huggingface" / "hub",
                "models--stabilityai--sd-turbo", "model_index.json", mb=2)

    mod.main(["--status", "--tier", "realtime"])

    out = capsys.readouterr().out
    assert "still holds 1 model folder" in out
    assert "--adopt" in out
