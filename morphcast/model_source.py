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


def mirror_model_id(model_id: str | None, official_default: str) -> str:
    """Engine-side resolution: map only official defaults, pass customs through.

    - empty model_id        -> official_default -> mirror if configured
    - official_default given -> mirror if configured
    - anything else          -> returned untouched (local path / custom repo),
      unless an exact "repos" override exists for it in hf_mirror.json
    """
    base = (model_id or "").strip() or official_default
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
