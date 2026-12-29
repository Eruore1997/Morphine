"""Where the weights live: inside the app folder, not a hidden user cache.

History: model weights used to land in huggingface_hub's default cache,
C:\\Users\\<you>\\.cache\\huggingface\\hub on Windows (~/.cache/huggingface/hub
elsewhere). That surprised everyone — "where did 120 GB go?" — and broke the
"copy the folder to another machine / plug in a big drive" workflow. From
v1.9.1 the Hugging Face cache is <app folder>\\models\\hf by default:

    <app>/models/hf/models--stabilityai--sd-turbo/...

One-time move: the first run of this version moves every models--* folder
from the old user-profile cache into the new in-app location (a plain
rename on the same drive — instant, no re-download). Rules:

  * MORPHCAST_MODELS_DIR=D:\\path   weights home anywhere you like
  * MORPHCAST_NO_RELOCATE=1        keep the old behaviour entirely
  * HF_HOME / HF_HUB_CACHE set by you (Docker image, cloud worker) wins —
    we never override an explicit Hugging Face setting
  * if the move cannot complete (target drive full), the app falls back to
    the old cache location for that run and retries next start — nothing
    re-downloads either way

Scripts: python scripts/download_models.py --adopt moves manually (with
progress), --prune deletes *.incomplete partial-download leftovers.

stdlib-only on purpose: imported from morphcast/__init__ before torch.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ENV_MODELS_DIR = "MORPHCAST_MODELS_DIR"
ENV_DISABLE = "MORPHCAST_NO_RELOCATE"
_HUB_SUBDIR = "hf"
_PRUNE_SUFFIX = ".incomplete"


# ── locations ──────────────────────────────────────────────────────────────

def app_root() -> Path:
    """Folder that contains the morphcast package (the "script folder")."""
    return Path(__file__).resolve().parents[1]


def models_root() -> Path:
    """Weights home: <app>/models, or MORPHCAST_MODELS_DIR when set."""
    override = os.environ.get(ENV_MODELS_DIR, "").strip()
    if override:
        return Path(override).expanduser()
    return app_root() / "models"


def hub_cache_dir() -> Path:
    """In-app Hugging Face cache handed to huggingface_hub via env vars."""
    return models_root() / _HUB_SUBDIR


def user_pinned_cache() -> bool:
    """True when HF_HOME / HF_HUB_CACHE was set deliberately (Docker, worker,
    power user) — relocation stays hands-off in that case."""
    return bool(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
                or os.environ.get("HF_HOME"))


def default_legacy_cache() -> Path:
    """The old default cache huggingface_hub used before relocation —
    deliberately env-independent so --prune / --adopt can always find it,
    even in a process where relocation already set the env vars."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "huggingface" / "hub"


# ── helpers ────────────────────────────────────────────────────────────────

def dir_gb(path: Path) -> float:
    """Folder size in GB (files only, symlink targets followed)."""
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total / 1e9


def _set_env(new_hub: Path) -> None:
    """Point every Hugging Face cache variable at the in-app folder.

    HF_HOME is deliberately left alone: it also holds the login token store
    and other state we have no reason to move.
    """
    new = str(new_hub)
    os.environ["HF_HUB_CACHE"] = new
    os.environ["HUGGINGFACE_HUB_CACHE"] = new
    # older transformers/diffusers releases read this legacy name
    os.environ["TRANSFORMERS_CACHE"] = new


# ── adoption: move old-cache folders into the in-app home ─────────────────

def _adopt_legacy(new_hub: Path) -> tuple[int, float, bool]:
    """Move every models--* folder from the legacy cache into new_hub.

    Returns (moved_count, leftover_gb, ok). leftover_gb counts folders whose
    twin already exists in new_hub (kept for --prune to reclaim). ok=False
    means at least one folder could not be moved (target drive full?); the
    caller then keeps the legacy location so nothing turns invisible.
    """
    legacy = default_legacy_cache()
    if not legacy.is_dir():
        return 0, 0.0, True
    new_hub.mkdir(parents=True, exist_ok=True)
    moved = 0
    leftover_gb = 0.0
    for src in sorted(legacy.glob("models--*")):
        if not src.is_dir():
            continue
        dst = new_hub / src.name
        if dst.is_dir():
            leftover_gb += dir_gb(src)       # already adopted before — prune it
            continue
        try:
            shutil.move(str(src), str(dst))
            moved += 1
        except Exception:    # noqa: BLE001 — disk full, permissions, whatever
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)   # drop the half copy
            return moved, leftover_gb, False
    return moved, leftover_gb, True


def _rollback_adopted(new_hub: Path) -> None:
    """Best-effort: return already-moved folders to the legacy cache so a
    failed adoption leaves the old layout complete (the app keeps working)."""
    legacy = default_legacy_cache()
    legacy.mkdir(parents=True, exist_ok=True)
    for dst in sorted(new_hub.glob("models--*")):
        src = legacy / dst.name
        if src.is_dir():
            continue                  # never moved (or already back home)
        try:
            shutil.move(str(dst), str(src))
        except Exception:            # noqa: BLE001 — keep whatever worked
            continue


# ── startup bootstrap ──────────────────────────────────────────────────────

def startup(force: bool = False) -> None:
    """Import-time bootstrap (morphcast/__init__): relocate the HF cache into
    the app folder and adopt the old cache once. Never raises; always fast
    when there is nothing to do (one scandir). force=True only skips the
    pytest hermeticity guard — the disable/pinned-env rules always apply."""
    try:
        if not force and "pytest" in sys.modules:
            return               # tests wire env explicitly — stay hermetic
        if os.environ.get(ENV_DISABLE, "").strip().lower() in ("1", "true", "yes"):
            return
        if user_pinned_cache():
            return               # Docker image / cloud worker / your own HF_HOME
        new = hub_cache_dir()
        moved, leftover_gb, ok = _adopt_legacy(new)
        if ok:
            _set_env(new)
            if moved:
                print(f"[morphcast] moved {moved} model folder(s) into "
                      f"{new} — weights now live inside the app folder")
            if leftover_gb > 0.01:
                print(f"[morphcast] {leftover_gb:.1f} GB of leftover partial "
                      f"downloads remain in the old cache — reclaim with: "
                      f"python scripts/download_models.py --prune")
        else:
            print(f"[morphcast] could not move weights into {new} — is the "
                  f"target drive full? Staying with the old cache location "
                  f"for this run; free some space and restart (or run: "
                  f"python scripts/download_models.py --adopt)")
            _rollback_adopted(new)
    except Exception as exc:         # noqa: BLE001 — must never break startup
        print(f"[morphcast] model-folder bootstrap skipped ({exc})")


def adopt_and_relocate() -> int:
    """Manual --adopt entry point: same move as startup, with a progress line
    per folder. Returns the number of folders moved."""
    new = hub_cache_dir()
    legacy = default_legacy_cache()
    if user_pinned_cache():
        print("HF cache is pinned by HF_HOME/HF_HUB_CACHE — leaving it alone. "
              "Unset those variables if you want the in-app models folder.")
        return 0
    if not legacy.is_dir():
        print(f"nothing to adopt — {legacy} does not exist")
        _set_env(new)
        print(f"weights home: {new}")
        return 0
    moved = 0
    for src in sorted(legacy.glob("models--*")):
        if not src.is_dir():
            continue
        dst = new / src.name
        if dst.is_dir():
            print(f"  skip {src.name} — already in the new home")
            continue
        gb = dir_gb(src)
        print(f"  moving {src.name}  ({gb:.1f} GB) ...")
        try:
            shutil.move(str(src), str(dst))
            moved += 1
        except Exception as exc:     # noqa: BLE001
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            print(f"  FAILED {src.name}: {exc}\\n"
                  f"  target drive full? Free space and re-run --adopt.")
            break
    if moved:
        print(f"moved {moved} folder(s) into {new}")
    _set_env(new)
    print(f"weights home: {new}")
    return moved


# ── prune: delete *.incomplete partial-download leftovers ──────────────────

def prune_incomplete(root: Path) -> tuple[int, float]:
    """Delete every *.incomplete file under a hub cache root. Interrupted
    snapshot downloads leave those blobs behind; deleting them is safe (the
    affected files simply download from scratch next time). Returns
    (files_deleted, gb_freed)."""
    if not root.is_dir():
        return 0, 0.0
    count = 0
    freed = 0
    for p in sorted(root.rglob(f"*{_PRUNE_SUFFIX}")):
        try:
            if p.is_file():
                size = p.stat().st_size
                p.unlink()
                count += 1
                freed += size
        except OSError:
            continue
    return count, freed / 1e9
