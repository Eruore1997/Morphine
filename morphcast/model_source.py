"""Weight source selection: official Hugging Face repos or the owner's mirror.

Why a mirror exists: upstream model repos can be gated, renamed, rate-limited
or taken down without notice. The publisher re-uploads the exact weights the
app needs to their own Hugging Face account, and both the model downloader
(scripts/download_models.py) and every engine then resolve weights from the
mirror FIRST — silently falling back to the official repo when the mirror is
unreachable. A mirror repo keeps the official repo's name, one repo per
model: with owner "alice", stabilityai/sd-turbo resolves to alice/sd-turbo.

Three ways to point Morphcast at your mirror (strongest match wins):
  1. environment variable   MORPHCAST_HF_MIRROR_OWNER=<your-username>
     (machine-local override; setup.bat / run.bat pick it up automatically)
  2. morphcast/hf_mirror.json inside the app package — ships inside the
     build you distribute, so every installer automatically pulls from
     YOUR account even if the buyer never configures anything
  3. hf_mirror.json in the project root (same shape, handy during dev)

The JSON supports two fields:
    {
      "owner": "your-username",
      "repos": {"stabilityai/sd-turbo": "your-username/my-sd-turbo"}
    }
"owner" maps every known model to a same-named repo under your account;
"repos" overrides single repos with an exact id (custom names allowed).

Precedence: script flag > repos-map exact match > env owner > json owner >
official repo. Engine model_id values that are NOT official defaults (local
paths, custom repos) always pass through untouched.

This module is stdlib-only on purpose: engines import it before torch.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ENV_OWNER = "MORPHCAST_HF_MIRROR_OWNER"
CONFIG_FILENAME = "hf_mirror.json"

_CACHE: dict | None = None
_CLI_OWNER: str | None = None      # None = unset; "" = force official-only


def config_paths() -> list[Path]:
    """Where hf_mirror.json may live: package dir first, then project root."""
    here = Path(__file__).resolve().parent
    return [here / CONFIG_FILENAME, here.parents[1] / CONFIG_FILENAME]


def cli_override(owner: str | None) -> None:
    """Script-level override (strongest source). Pass "" to force official."""
    global _CLI_OWNER, _CACHE
    _CLI_OWNER = owner
    _CACHE = None


def load_config(force: bool = False) -> dict:
    """Resolve mirror settings from env + json files. Cached; force rereads."""
    global _CACHE
    if _CACHE is None or force:
        cfg: dict = {"owner": "", "repos": {}}
        env = os.environ.get(ENV_OWNER, "").strip()
        if env:
            cfg["owner"] = env
        for path in config_paths():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            owner = str(data.get("owner") or "").strip()
            if owner and not cfg["owner"]:
                cfg["owner"] = owner
            repos = data.get("repos")
            if isinstance(repos, dict):
                for src, dst in repos.items():
                    if src and dst:
                        cfg["repos"][str(src)] = str(dst)
        if _CLI_OWNER is not None:
            cfg["owner"] = _CLI_OWNER.strip()
        _CACHE = cfg
    return _CACHE


def mirror_repo_for(official_repo: str) -> str | None:
    """Mirror repo id for a known-official repo id, or None to stay official."""
    cfg = load_config()
    repos = cfg.get("repos") or {}
    if official_repo in repos:
        return repos[official_repo]
    owner = cfg.get("owner") or ""
    if owner:
        return f"{owner}/{official_repo.rsplit('/', 1)[-1]}"
    return None


def official_weights_cached(repo_id: str) -> bool:
    """True when the official repo already has real weight blobs in the local
    hub cache (any snapshot file > 1 MB). stdlib-only, env-aware, cheap.

    Used to stop the classic duplication bug: with a mirror configured, a
    machine that already downloaded the OFFICIAL weights must keep loading
    them — remapping the id to models--<mirror>--... would make every loader
    treat the repo as missing and start a full second download (doubling the
    disk usage) even though the weights are sitting right there.
    """
    snapshots = hub_cache_dir() / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    if not snapshots.is_dir():
        return False
    for path in snapshots.rglob("*"):
        try:
            if path.is_file() and path.stat().st_size > 1_000_000:
                return True
        except OSError:
            continue
    return False


def mirror_model_id(model_id: str | None, official_default: str) -> str:
    """Engine-side resolution: map only official defaults, pass customs through.

    - empty model_id        -> official_default -> mirror if configured
    - official_default given -> mirror if configured
    - anything else          -> returned untouched (local path / custom repo),
      unless an exact "repos" override exists for it in hf_mirror.json
    - BUT when the official repo's weights are already in the local cache the
      official id is always kept: loading a mirror copy would re-download.
    """
    base = (model_id or "").strip() or official_default
    if base == official_default and official_weights_cached(base):
        return base
    cfg = load_config()
    repos = cfg.get("repos") or {}
    if base in repos:
        return repos[base]
    if base == official_default:
        mapped = mirror_repo_for(base)
        if mapped:
            return mapped
    return base


def describe_mirror() -> str:
    """One-line human summary for --status output."""
    cfg = load_config()
    parts: list[str] = []
    if cfg.get("owner"):
        source = "cli" if _CLI_OWNER else ("env" if os.environ.get(ENV_OWNER, "").strip() else "hf_mirror.json")
        parts.append(f"owner={cfg['owner']} ({source})")
    if cfg.get("repos"):
        parts.append(f"{len(cfg['repos'])} exact repo override(s)")
    return " + ".join(parts) if parts else "off — official Hugging Face repos"


# ── GGUF auto-locate: make "quantization = gguf" work without a path ────────

def hub_cache_dir() -> Path:
    """Mirror huggingface_hub's cache resolution without importing it.

    Order: HF_HUB_CACHE (or HUGGINGFACE_HUB_CACHE), then $HF_HOME/hub, then
    the default ~/.cache/huggingface/hub — the same place
    scripts/download_models.py puts the weights.
    """
    env = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    return Path(base) / "hub"


def find_cached_gguf(family: str, quant: str = "") -> Path | None:
    """Find a downloaded .gguf transformer file in the Hugging Face cache.

    `family` is a case-insensitive fragment of the repo name, e.g.
    "Qwen-Image-Edit" matches models--QuantStack--Qwen-Image-Edit-2509-GGUF,
    "Lucy-Edit" matches models--befox--Lucy-Edit-Dev-GGUF. When `quant` is
    given (e.g. "Q4_K_M", "Q5_0") a file whose name contains it wins; the
    largest .gguf in the family wins otherwise. None when nothing is cached
    yet — callers turn that into a "run setup.bat / download_models.py"
    message instead of a bare "no .gguf file given".
    """
    cache = hub_cache_dir()
    if not cache.exists():
        return None
    fam = family.lower()
    best: tuple[int, Path] | None = None          # (score, path)
    for repo_dir in sorted(cache.glob("models--*--*")):
        if fam not in repo_dir.name.lower():
            continue
        for path in repo_dir.rglob("*.gguf"):
            try:
                if not path.is_file() or path.stat().st_size < 50_000_000:
                    continue                        # stubs/READMEs, not weights
                size = path.stat().st_size
            except OSError:
                continue
            quant_hit = 1 if (quant and quant.lower() in path.name.lower()) else 0
            score = (quant_hit, size)               # quant match first, then size
            if best is None or score > best[0]:
                best = (score, path)
    return best[1] if best is not None else None
