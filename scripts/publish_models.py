#!/usr/bin/env python3
"""Upload the weights you already downloaded to YOUR Hugging Face account.

One-time publisher for the mirror feature: every model Morphcast uses is
re-uploaded to a repo under your account (same repo name as the official
one, e.g. alice/sd-turbo). After that, install machines resolve weights
from YOUR account first — upstream takedowns, gates and rate limits stop
mattering. See "Your own Hugging Face mirror" in the README.

What it uploads
  source of truth is whatever is already on this machine: the Hugging Face
cache (~/.cache/huggingface/hub) or a --root staging folder created with
download_models.py --root. Only the files download_models.py fetched are
uploaded (e.g. the ~2.5 GB fp16 subset of SD-Turbo, not the 12.9 GB repo).

Setup (once per machine that publishes)
  1. create a free account at huggingface.co (this is separate from GitHub)
  2. create a WRITE access token: huggingface.co/settings/tokens
  3. hand the token to this script, either
        set HF_TOKEN=hf_...          (Windows)
        export HF_TOKEN=hf_...       (macOS/Linux)
     or  huggingface-cli login
  Repos are created automatically (public by default; --private flips them).

Usage
  python scripts/publish_models.py --tier realtime --owner yourname
  python scripts/publish_models.py --tier gguf --owner yourname --private
  python scripts/publish_models.py --tier all --root ./models --owner yourname
  python scripts/publish_models.py --include lucy-gguf --quant Q8_0 --owner yourname
  python scripts/publish_models.py --tier realtime --owner yourname --dry-run

License note: re-hosting must comply with each model's own license — check
the model card before publishing (e.g. Lucy Edit Dev is non-commercial).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(ROOT))     # morphcast package (model_source)


def load_downloader():
    """Reuse download_models.py's ENTRIES/TIERS/locate_repo — one source of truth."""
    path = SCRIPTS / "download_models.py"
    spec = importlib.util.spec_from_file_location("morphcast_download_models", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def newest_snapshot(snapshots_dir: Path) -> Path | None:
    """Pick the most recently modified snapshot commit that has files."""
    best: tuple[float, Path] | None = None
    for snap in snapshots_dir.iterdir():
        if not snap.is_dir():
            continue
        has_file = any(p.is_file() for p in snap.rglob("*"))
        if not has_file:
            continue
        mtime = max((p.stat().st_mtime for p in snap.rglob("*") if p.is_file()),
                    default=0.0)
        if best is None or mtime > best[0]:
            best = (mtime, snap)
    return best[1] if best else None


def find_local_copy(entry, root: Path | None, cache_dir: Path,
                    extra_repo_ids: list[str] | None = None) -> Path | None:
    """Where this machine's copy of `entry` lives: staged folder or HF cache.

    Cache lookup tries the official repo id first, then any mirror-named
    copies (weights previously downloaded FROM a mirror land under
    models--<mirror-owner>--<name>).
    """
    if root is not None:
        staged = root / entry.repo.replace("/", "__")
        return staged if staged.exists() else None
    from morphcast.model_source import mirror_repo_for

    candidates = [entry.repo]
    mirrored = mirror_repo_for(entry.repo)
    if mirrored:
        candidates.append(mirrored)
    for repo_id in extra_repo_ids or []:
        candidates.append(repo_id)
    for repo_id in dict.fromkeys(candidates):
        snapshots = cache_dir / ("models--" + repo_id.replace("/", "--")) / "snapshots"
        if snapshots.exists():
            snap = newest_snapshot(snapshots)
            if snap is not None:
                return snap
    return None


def target_repo(entry, owner: str) -> str:
    """Mirror repo id: exact hf_mirror.json override, else owner/<same-name>."""
    from morphcast.model_source import load_config

    repos = load_config().get("repos") or {}
    if entry.repo in repos:
        return repos[entry.repo]
    return f"{owner}/{entry.repo.rsplit('/', 1)[-1]}"


def main(argv: list[str] | None = None) -> int:
    mod = load_downloader()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", choices=sorted(mod.TIERS),
                        default=None, help="which bundle to publish (default: realtime)")
    parser.add_argument("--for-engine", default=None, choices=sorted(mod.ENGINE_TO_KEYS),
                        help="publish exactly what one engine needs")
    parser.add_argument("--include", action="append", default=[],
                        help="also publish one specific entry (repeatable)")
    parser.add_argument("--quant", default=None,
                        help="GGUF quant to publish (e.g. Q4_K, Q8_0, all)")
    parser.add_argument("--owner", default=None, metavar="NAME",
                        help="your Hugging Face username (default: MORPHCAST_HF_MIRROR_OWNER "
                             "or hf_mirror.json owner)")
    parser.add_argument("--root", default=None, metavar="DIR",
                        help="read weights from a --root staging folder instead of the HF cache")
    parser.add_argument("--private", action="store_true",
                        help="create the mirror repos as private (installs then need HF_TOKEN)")
    parser.add_argument("--token", default=None, metavar="HF_TOKEN",
                        help="write access token (better: HF_TOKEN env or huggingface-cli login)")
    parser.add_argument("--dry-run", action="store_true",
                        help="show what would be uploaded, touch nothing")
    args = parser.parse_args(argv)

    from morphcast.model_source import cli_override, load_config

    if args.owner:
        cli_override(args.owner)
    owner = load_config().get("owner") or ""
    if not owner:
        print("no mirror owner configured — pass --owner yourname, or set")
        print(f"  MORPHCAST_HF_MIRROR_OWNER, or fill owner in morphcast/hf_mirror.json")
        return 2

    keys = mod.scope_keys(args.tier, args.for_engine)
    keys = list(dict.fromkeys(keys + list(args.include))) or ["sd-turbo"]
    root = Path(args.root).expanduser() if args.root else None

    print(f"publishing {len(keys)} repo(s) to Hugging Face account '{owner}'"
          f"{' (PRIVATE repos)' if args.private else ''}"
          f"{' (dry run)' if args.dry_run else ''}")
    print(f"token: {'--token arg' if args.token else 'HF_TOKEN env' if os.environ.get('HF_TOKEN') else 'stored huggingface-cli login'}")

    if not args.dry_run:
        try:
            from huggingface_hub import HfApi
        except ImportError:
            print("missing dependency — run:  pip install huggingface_hub")
            return 1
        api = HfApi(token=args.token or os.environ.get("HF_TOKEN") or None)

    plan, failed = [], []
    for key in keys:
        entry = mod.ENTRIES[key]
        target = target_repo(entry, owner)
        src = find_local_copy(entry, root, mod.hub_cache_dir(),
                              extra_repo_ids=[target])
        if src is None:
            print(f"\n─ {entry.repo}: no local copy found — skip")
            print(f"    fetch it first:  python scripts/download_models.py --include {key}")
            failed.append(key)
            continue
        gb = mod.walk_size_gb(src)
        if args.dry_run:
            print(f"\n─ {entry.repo}  →  {target}")
            print(f"    from: {src}  ({gb:.2f} GB on disk)")
            plan.append((entry.repo, target, gb))
            continue
        print(f"\n─ {entry.repo}  →  {target}  ({gb:.2f} GB)")
        try:
            api.create_repo(repo_id=target, repo_type="model",
                            private=args.private, exist_ok=True)
            api.upload_folder(
                folder_path=str(src), repo_id=target, repo_type="model",
                commit_message=f"Morphcast mirror of {entry.repo}",
                ignore_patterns=[".cache/*", ".no_exist/*", "*.incomplete", ".gitattributes"],
            )
            print(f"    uploaded → https://huggingface.co/{target}")
        except Exception as exc:  # noqa: BLE001
            print(f"    FAILED: {exc}")
            failed.append(key)

    if args.dry_run:
        total = sum(gb for _, _, gb in plan)
        print(f"\ndry run: {len(plan)} repo(s), ~{total:.2f} GB would be uploaded. "
              f"Re-run without --dry-run to publish.")
        return 0 if plan else 1

    print("\n== done ==")
    if failed:
        print(f"failed / skipped: {', '.join(failed)}")
    print("install machines now resolve weights from your mirror when either:")
    print(f"  a) env var:      set MORPHCAST_HF_MIRROR_OWNER={owner}")
    print(f"  b) config file:  morphcast/hf_mirror.json  ->  {{\"owner\": \"{owner}\"}}")
    print("The downloader falls back to the official repo automatically if a")
    print("mirror repo is unreachable, so partial mirrors stay useful.")
    print("\nLicense reminder: re-hosting must comply with each model's own")
    print("license — check the model cards (e.g. Lucy Edit Dev: non-commercial).")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
