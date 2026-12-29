#!/usr/bin/env python3
"""Download Morphcast's model weights from Hugging Face — pick your tier.

Why a downloader instead of models inside the repo/zip?
  GitHub hard-caps single files at 100 MB and the weights run 2.5–58 GB per
  model, so models can never live in a Git repo or a normal zip. Instead you
  run ONE command at install time; downloads are resumable, public (no API
  key), and cached in the app's own models/ folder. Re-running skips what
  you already have — a finished download is NEVER fetched again, no matter
  which repo name (official or mirror) it landed under.

Weight storage (v1.9.1+)
  Weights live INSIDE the app folder: <app>/models/hf (move the whole home
  with MORPHCAST_MODELS_DIR; a pre-set HF_HOME/HF_HUB_CACHE always wins).
  The first app start moves whatever it finds in the old user-profile cache
  (~/.cache/huggingface) into that folder automatically — no re-download.
  Manual controls:
    python scripts/download_models.py --adopt    # move old-cache folders in
    python scripts/download_models.py --prune    # delete *.incomplete partials

Usage
  python scripts/download_models.py --list                 # sizes per tier
  python scripts/download_models.py --status               # what is on disk NOW
  python scripts/download_models.py --status --tier realtime
  python scripts/download_models.py --tier realtime        # SD-Turbo (~2.5 GB)
  python scripts/download_models.py --tier gguf            # quantised Lucy+Qwen
  python scripts/download_models.py --tier keyframe        # full fp16 editors
  python scripts/download_models.py --tier all
  python scripts/download_models.py --for-engine rival-rt  # just what it needs
  python scripts/download_models.py --tier gguf --quant Q8_0
  python scripts/download_models.py --tier realtime --root ./models  # offline reuse

Pulling weights from YOUR OWN Hugging Face mirror (survives upstream
repo takedowns/gates — see "Your own Hugging Face mirror" in the README):
  set MORPHCAST_HF_MIRROR_OWNER=yourname      # env, one-off machines
  python scripts/download_models.py --tier realtime --mirror-owner yourname
  python scripts/download_models.py --tier realtime --no-mirror   # official only
Upload your local copy once with scripts/publish_models.py. Mirror-first,
automatic fallback to the official repo if the mirror is unreachable.

Sizes marked ~ are approximations — check the linked model card. Every repo
below was verified to exist (ids + file lists, Dec 2026).
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
import sys
from pathlib import Path

# make the morphcast package importable no matter the caller's cwd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from morphcast.model_source import (cli_override, describe_mirror,
                                        mirror_repo_for)
except ImportError:     # bare copy without the package — mirror simply off
    ENV_OWNER = "MORPHCAST_HF_MIRROR_OWNER"

    def cli_override(owner):
        pass

    def describe_mirror():
        return "off — morphcast package not importable"

    def mirror_repo_for(repo):
        return None


class Entry:
    def __init__(self, key: str, repo: str, approx: str, note: str,
                 files=None, default_quant: str | None = None, gb: float = 0.0) -> None:
        self.key = key
        self.repo = repo
        self.approx = approx          # human-readable size hint
        self.gb = gb                  # approximate on-disk size, for tier totals
        self.note = note
        self.files = files            # None = whole repo; else allow_patterns
        self.default_quant = default_quant

    def patterns(self, quant: str | None) -> list[str] | None:
        if self.files is None:
            return None
        if quant is None or quant == "default":
            quant = self.default_quant
        if quant in (None, "all", "default"):
            return self.files
        return [self._apply(quant, pat) for pat in self.files]

    def _apply(self, quant: str, pat: str) -> str:
        return pat.format(quant=quant) if "{quant}" in pat else pat


# ── the weight sources (repo ids verified Dec 2026) ────────────────────────
ENTRIES: dict[str, Entry] = {
    # diffusers layout; fp16-variant subset only (engine passes variant="fp16")
    "sd-turbo": Entry(
        "sd-turbo", "stabilityai/sd-turbo", "~2.5 GB",
        "StreamDiffusion per-frame engine (Rival RT fluid layer). Full repo is 12.9 GB; we fetch the fp16 variant subset.",
        files=["*.json", "*.txt", "*fp16*"], gb=2.5,
    ),
    "lucy": Entry(
        "lucy", "decart-ai/Lucy-Edit-1.1-Dev", "34.2 GB",
        "Lucy Edit 1.1 Dev — Decart's open-weight 5B instruction editor (identity-true swaps). License: non-commercial.",
        gb=34.2,
    ),
    "lucy-gguf": Entry(
        "lucy-gguf", "befox/Lucy-Edit-Dev-GGUF", "~2.9 GB (Q4_K)",
        "Pre-quantised Lucy Edit DiT for 8–12 GB cards. Used with --quantization gguf --gguf-path <file>.",
        files=["*{quant}*.gguf", "*.md"], default_quant="Q4_K", gb=2.9,
    ),
    "qwen": Entry(
        "qwen", "Qwen/Qwen-Image-Edit-2509", "57.7 GB",
        "Qwen Image Edit 2509 — the Apache-2.0 reference-image engine. Huge at bf16; most people want the GGUF build.",
        gb=57.7,
    ),
    "qwen-gguf": Entry(
        "qwen-gguf", "QuantStack/Qwen-Image-Edit-2509-GGUF", "~12 GB (Q4_K_M)",
        "Pre-quantised Qwen Edit for ~12–14 GB cards (Q5_0 ≈ 14.4 GB on disk).",
        files=["*{quant}*.gguf", "*.md"], default_quant="Q4_K_M", gb=12.0,
    ),
    "ltx": Entry(
        "ltx", "Lightricks/LTX-Video", "~11 GB (2B distilled file)",
        "LTX-Video 2B distilled single-file checkpoint. The full repo is 280 GB — we fetch one file (fp8: rerun with --quant fp8).",
        files=["ltxv-2b-0.9.8-distilled.safetensors"], gb=11.0,
    ),
}

TIERS: dict[str, list[str]] = {
    "baseline": [],                        # lightweight engine: zero downloads
    "realtime": ["sd-turbo"],
    "gguf": ["lucy-gguf", "qwen-gguf"],
    "keyframe": ["lucy", "qwen", "ltx"],
    "all": ["sd-turbo", "lucy-gguf", "qwen-gguf", "lucy", "qwen", "ltx"],
}

ENGINE_TO_KEYS: dict[str, list[str]] = {
    "lightweight": [],
    "streamdiffusion": ["sd-turbo"],
    "rival-rt": ["sd-turbo", "lucy-gguf"],   # fluid layer + quantised identity layer
    "lucy-edit": ["lucy-gguf", "lucy"],
    "ltx": ["ltx"],
    "qwen-edit": ["qwen-gguf", "qwen"],
}


# ── person-segmentation model (NOT a Hugging Face repo) ───────────────
# selfie_segmenter.tflite (~0.25 MB, Google's official MediaPipe host) powers
# the person matte for EVERY engine — without it the app runs in clean
# camera passthrough (background/scene swap off). Checked + fetched on
# every setup/download run so the baseline works out of the box.
def _seg_mod():
    """morphcast.segmentation lazily; None when the package is not importable."""
    try:
        from morphcast import segmentation as seg

        return seg
    except ImportError:
        return None


def segmenter_state() -> dict:
    """FOUND/MISSING + size + path for the segmentation model (no download)."""
    seg = _seg_mod()
    if seg is None:
        return {"state": "UNKNOWN", "gb": 0.0, "path": None}
    path = seg.locate_segmenter()
    if path is None:
        return {"state": "MISSING", "gb": 0.0, "path": None}
    return {"state": "FOUND", "gb": path.stat().st_size / 1e9, "path": str(path)}


def ensure_segmenter_weights() -> bool:
    """Fetch the segmentation model when missing; True when present after."""
    seg = _seg_mod()
    if seg is None:
        print("  segmentation model check skipped (morphcast package not importable)")
        return False
    path = seg.ensure_segmenter(progress=print)
    return path is not None


# ── status: what actually landed on disk? ──────────────────────────────────
def hub_cache_dir() -> Path:
    """Mirror huggingface_hub's cache resolution without importing it.

    Order: HF_HUB_CACHE (or HUGGINGFACE_HUB_CACHE), then $HF_HOME/hub, then
    the default ~/.cache/huggingface/hub — which on Windows is
    C:\\Users\\<you>\\.cache\\huggingface\\hub, NOT inside the app folder.
    """
    env = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    return Path(base) / "hub"


def walk_size_gb(path: Path) -> float:
    """Size of a folder in GB following file symlinks (HF snapshots are links)."""
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:      # broken symlink / permission — skip
            continue
    return total / 1e9


def locate_repo(repo: str, root: Path | None) -> Path | None:
    """Where the weights for one repo live on disk, or None if absent.

    Checks BOTH cache names: the official repo id and the mirror repo id
    (weights downloaded from your mirror are cached under models--<mirror>).
    """
    if root is not None:
        staged = root / repo.replace("/", "__")
        return staged if staged.exists() else None
    candidates = ["models--" + repo.replace("/", "--")]
    mirror = mirror_repo_for(repo)
    if mirror:
        candidates.append("models--" + mirror.replace("/", "--"))
    for name in candidates:
        snapshots = hub_cache_dir() / name / "snapshots"
        if snapshots.exists():
            return snapshots
    return None


def existing_cache_name(repo: str) -> str | None:
    """models--<name> folder that already holds bytes for this repo (official
    first, then mirror). A follow-up download must resume THERE — fetching
    the same weights under the other name would fork a twin copy and double
    the disk usage (the v1.9.0 mirror bug)."""
    candidates = ["models--" + repo.replace("/", "--")]
    mirror = mirror_repo_for(repo)
    if mirror:
        candidates.append("models--" + mirror.replace("/", "--"))
    for name in candidates:
        if (hub_cache_dir() / name).is_dir():
            return name
    return None


def repo_state(repo: str, patterns: list[str] | None, root: Path | None) -> dict:
    """FOUND / PARTIAL / MISSING with real on-disk size for one repo."""
    path = locate_repo(repo, root)
    if path is None:
        return {"state": "MISSING", "gb": 0.0, "path": None, "partial": False}

    files = [p for p in path.rglob("*") if p.is_file()]
    partial = any(p.name.endswith(".incomplete") for p in path.rglob("*.incomplete"))
    if patterns:
        big = [p for p in files
               if any(fnmatch.fnmatch(p.name, pat.replace("{quant}", "*"))
                      for pat in patterns)
               and p.stat().st_size > 1_000_000]     # ignore README/metadata
    else:
        big = [p for p in files if p.stat().st_size > 1_000_000]
    gb = sum(p.stat().st_size for p in files) / 1e9
    if not big:
        return {"state": "EMPTY", "gb": gb, "path": path, "partial": partial}
    if partial:
        return {"state": "PARTIAL", "gb": gb, "path": path, "partial": True}
    return {"state": "FOUND", "gb": gb, "path": path, "partial": False}


def scope_keys(tier: str | None, for_engine: str | None) -> list[str]:
    keys: list[str] = []
    if for_engine:
        keys.extend(ENGINE_TO_KEYS[for_engine])
    if tier:
        keys.extend(TIERS[tier])
    return list(dict.fromkeys(keys)) or list(ENTRIES)   # no scope → everything


def legacy_cache_note() -> str | None:
    """One-line hint when the old user-profile cache still holds folders."""
    try:
        from morphcast.model_paths import default_legacy_cache, dir_gb
    except ImportError:
        return None
    legacy = default_legacy_cache()
    active = hub_cache_dir()
    try:
        if legacy.resolve() == active.resolve() or not legacy.is_dir():
            return None
    except OSError:
        return None
    dirs = [d for d in legacy.glob("models--*") if d.is_dir()]
    if not dirs:
        return None
    gb = sum(dir_gb(d) for d in dirs)
    return (f"  old cache        : {legacy} still holds {len(dirs)} model "
            f"folder(s), {gb:.1f} GB\n"
            f"                     merge them in: python scripts/download_models.py --adopt"
            f"   ·  reclaim space: --prune")


def cmd_prune() -> int:
    """Delete *.incomplete partial-download leftovers in every cache location
    we know about. Safe: an .incomplete file is just the unfinished tail of an
    interrupted download — the affected file simply fetches from scratch next
    time; finished weights are never touched."""
    from morphcast.model_paths import default_legacy_cache, dir_gb, prune_incomplete

    total_files, total_gb = 0, 0.0
    active = hub_cache_dir()
    legacy = default_legacy_cache()
    roots: list[tuple[str, Path]] = [("active weights home", active)]
    try:
        same = legacy.resolve() == active.resolve()
    except OSError:
        same = False
    if not same:
        roots.append(("old user-profile cache", legacy))
    for label, root in roots:
        print(f"{label}: {root}")
        if not root.is_dir():
            print("  nothing there\n")
            continue
        count, gb = prune_incomplete(root)
        total_files += count
        total_gb += gb
        print(f"  deleted {count} partial file(s) — {gb:.2f} GB freed")
        if label.startswith("old"):
            twins = [d.name for d in legacy.glob("models--*")
                     if (active / d.name).is_dir()]
            if twins:
                dup_gb = sum(dir_gb(legacy / n) for n in twins)
                print(f"  NOTE: {len(twins)} folder(s) are duplicated in the "
                      f"active home ({dup_gb:.1f} GB). Once the app runs fine "
                      f"from the new home, delete the old copies to reclaim "
                      f"that space.")
        print()
    print(f"total freed: {total_gb:.2f} GB ({total_files} file(s))")
    return 0


def cmd_status(tier: str | None = None, for_engine: str | None = None,
               root: Path | None = None, quiet: bool = False) -> int:
    """Print which weights are on disk right now; exit 5 when something is missing."""
    store = root if root is not None else hub_cache_dir()
    keys = scope_keys(tier, for_engine)
    rows, present_gb, missing = [], 0.0, []
    for key in keys:
        entry = ENTRIES[key]
        st = repo_state(entry.repo, entry.patterns(None), root)
        rows.append((key, entry, st))
        if st["state"] == "FOUND":
            present_gb += st["gb"]
        else:
            missing.append(key)
    seg = segmenter_state()
    seg_state = seg["state"]

    if not quiet:
        print("== Morphcast model status ==")
        print(f"  weights location : {store}"
              + ("  (--root staging)" if root is not None else ""))
        print(f"  weight source    : {describe_mirror()}")
        old = legacy_cache_note()
        if old:
            print(old)
        seg_size = f"{seg['gb']:.2f} GB" if seg["gb"] > 0 else "—"
        print(f"  {'person segmentation (selfie_segmenter)':<47}{seg_state:<10}{seg_size:>9}   tiny · every engine")
        print(f"{'  model':<47}{'state':<10}{'on disk':>9}   expected")
        for key, entry, st in rows:
            tier_tags = [t for t, ks in TIERS.items() if key in ks and t != "all"]
            label = f"  {entry.repo} ({','.join(tier_tags)})"
            state = st["state"] if st["state"] != "EMPTY" else "EMPTY?"
            size = f"{st['gb']:.2f} GB" if st["gb"] > 0 else "—"
            flag = " · resumable download detected" if st["partial"] else ""
            print(f"{label:<47}{state:<10}{size:>9}   {entry.approx}{flag}")
        expected_gb = sum(ENTRIES[k].gb for k in keys)
        print(f"\n  scope          : {len(keys)} model(s)"
              f"{' · tier ' + tier if tier else ''}"
              f"{' · engine ' + for_engine if for_engine else ''}")
        print(f"  on disk now    : {present_gb + seg['gb']:.2f} GB")
        print(f"  still to fetch : ~{max(expected_gb - present_gb, 0):.1f} GB"
              if missing else "  nothing left to fetch")
        if missing or seg_state == "MISSING":
            print("\n  get the missing ones (resumable, public, no API key):")
            print(f"    python scripts/download_models.py --tier {tier or 'realtime'}")
        print()

    exit_missing = bool(missing) or seg_state == "MISSING"
    return 0 if not exit_missing else 5


def download(entry: Entry, quant: str | None, root: Path | None, dry: bool) -> None:
    patterns = entry.patterns(quant)
    size_hint = entry.approx
    print(f"\n─ {entry.repo}")
    print(f"  {entry.note}")
    print(f"  size ≈ {size_hint}")
    if patterns:
        shown = ", ".join(p.replace("{quant}", quant or entry.default_quant or "default") for p in patterns)
        print(f"  files: {shown}")
    if dry:
        print("  [dry-run] nothing downloaded")
        return
    if root is None:
        done = repo_state(entry.repo, patterns, None)
        if done["state"] == "FOUND":
            print(f"  already on disk ({done['gb']:.1f} GB) — skipping, "
                  "nothing to download")
            return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("  missing dependency — run:  pip install huggingface_hub")
        sys.exit(1)

    def _fetch(repo_id: str) -> None:
        kwargs = dict(repo_id=repo_id, allow_patterns=patterns)
        if root is not None:
            # staging dir keeps the OFFICIAL repo's name so locate_repo,
            # publish_models.py and offline reuse work regardless of source
            target = root / entry.repo.replace("/", "__")
            target.mkdir(parents=True, exist_ok=True)
            kwargs["local_dir"] = str(target)
        try:
            snapshot_download(**kwargs)
        except KeyboardInterrupt:
            print("  interrupted — re-run the same command to resume where it stopped")
            sys.exit(130)

    if root is not None:
        print(f"  -> {root / entry.repo.replace('/', '__')}")
    else:
        print("  -> the app's models/hf cache (or your HF_HOME), reused on every later run")

    # Whichever cache folder already holds bytes for this repo WINS — resume
    # it in place. Only when nothing exists yet do we prefer the mirror
    # (your account survives upstream takedowns/gates), falling back to the
    # official repo if the mirror is unreachable. Starting a fresh copy under
    # the other name would duplicate tens of GB (the v1.9.0 bug).
    mirror = mirror_repo_for(entry.repo)
    official_name = "models--" + entry.repo.replace("/", "--")
    have = existing_cache_name(entry.repo)
    if have == official_name:
        print(f"  source: {entry.repo}  (official — continuing the existing download)")
        try:
            _fetch(entry.repo)
        except Exception as exc:  # noqa: BLE001
            print(f"  download failed: {exc}\n  (gated repo? run: huggingface-cli login — then retry)")
            sys.exit(1)
        print("  done (resumable — re-running skips finished files)")
        return
    if have is not None and mirror:
        print(f"  source: {mirror}  (your mirror — continuing the existing download)")
        try:
            _fetch(mirror)
            print("  done (resumable — re-running skips finished files)")
            return
        except Exception as exc:  # noqa: BLE001 — SystemExit passes through
            print(f"  mirror failed: {exc}")
            print(f"  falling back to official {entry.repo}")
    elif mirror:
        print(f"  source: {mirror}  (your mirror)")
        try:
            _fetch(mirror)
            print("  done (resumable — re-running skips finished files)")
            return
        except Exception as exc:  # noqa: BLE001 — SystemExit passes through
            print(f"  mirror failed: {exc}")
            print(f"  falling back to official {entry.repo}")
    else:
        print(f"  source: {entry.repo}  (official)")
    try:
        _fetch(entry.repo)
    except Exception as exc:  # noqa: BLE001
        print(f"  download failed: {exc}\n  (gated repo? run: huggingface-cli login — then retry)")
        sys.exit(1)
    print("  done (resumable — re-running skips finished files)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show tiers, repos and sizes, then exit")
    parser.add_argument("--status", action="store_true",
                        help="check which weights are actually on disk (sizes, "
                             "partial downloads, cache location) and exit — code 5 "
                             "if anything in the selected scope is missing")
    parser.add_argument("--tier", choices=sorted(TIERS), default=None,
                        help="which bundle to download (default: realtime)")
    parser.add_argument("--all", action="store_true", dest="all_tier",
                        help="same as --tier all (every model, ~120 GB)")
    parser.add_argument("--for-engine", choices=sorted(ENGINE_TO_KEYS), default=None,
                        help="download exactly what one engine needs")
    parser.add_argument("--quant", default=None,
                        help="GGUF quant to fetch (e.g. Q4_K, Q4_K_M, Q5_0, Q8_0, fp8, all) "
                             "[defaults: Lucy Q4_K, Qwen Q4_K_M]")
    parser.add_argument("--include", action="append", default=[],
                        metavar="KEY", choices=sorted(ENTRIES),
                        help="also download one specific entry (repeatable)")
    parser.add_argument("--root", default=None, metavar="DIR",
                        help="stage weights into DIR/<repo> instead of the HF cache — "
                             "copy that folder to another machine for offline installs")
    parser.add_argument("--mirror-owner", default=None, metavar="NAME",
                        help="pull weights from NAME/<repo-name> on Hugging Face "
                             "first (your mirror), official repo as fallback — "
                             "overrides MORPHCAST_HF_MIRROR_OWNER and hf_mirror.json")
    parser.add_argument("--no-mirror", action="store_true",
                        help="ignore any configured mirror and use official repos only")
    parser.add_argument("--adopt", action="store_true",
                        help="move weights from the old user-profile cache "
                             "(~/.cache/huggingface) into the app's models/hf "
                             "folder — normally automatic on first app start")
    parser.add_argument("--prune", action="store_true",
                        help="delete *.incomplete partial-download leftovers "
                             "from every known cache location and report the "
                             "space freed")
    parser.add_argument("--dry-run", action="store_true", help="list what would be downloaded")
    args = parser.parse_args(argv)

    if args.all_tier:
        args.tier = "all"          # --all alias → --tier all

    if args.mirror_owner:
        cli_override(args.mirror_owner)
    elif args.no_mirror:
        cli_override("")     # force official-only, ignore env + json

    if args.adopt:
        from morphcast.model_paths import adopt_and_relocate

        adopt_and_relocate()
        return 0

    if args.prune:
        return cmd_prune()

    if args.list:
        print("Morphcast weight bundles (all public Hugging Face, no API keys):\n")
        for tier, keys in TIERS.items():
            if not keys:
                print(f"  {tier:9} — nothing to download (lightweight engine runs on CPU)")
                continue
            total = sum(ENTRIES[k].gb for k in keys)
            print(f"  {tier:9} — {' + '.join(keys)}   ≈ {total:.1f} GB on disk")
            for key in keys:
                entry = ENTRIES[key]
                print(f"      {entry.repo:<42} ≈ {entry.approx}")
        print("\nEngine shortcuts (--for-engine):")
        for engine, keys in ENGINE_TO_KEYS.items():
            print(f"  {engine:16} -> {', '.join(keys) if keys else 'nothing (CPU only)'}")
        return 0

    if args.status:
        root = Path(args.root).expanduser() if args.root else None
        return cmd_status(args.tier, args.for_engine, root)

    keys: list[str] = []
    if args.for_engine:
        keys.extend(ENGINE_TO_KEYS[args.for_engine])
    if args.tier:
        keys.extend(TIERS[args.tier])
    keys.extend(args.include)
    if not keys:
        print("nothing selected — pass --tier (see --list). Defaulting to --tier realtime\n")
        keys = TIERS["realtime"]
    keys = list(dict.fromkeys(keys))     # dedupe, keep order
    root = Path(args.root).expanduser() if args.root else None

    # pre-flight: say what this costs and whether the disk can take it
    planned_gb = sum(ENTRIES[k].gb for k in keys)
    target_dir = root if root is not None else hub_cache_dir()
    probe = target_dir if target_dir.exists() else (target_dir.parent or Path("."))
    try:
        free_gb = shutil.disk_usage(probe).free / 1e9
    except OSError:
        free_gb = -1.0
    print(f"downloading {len(keys)} repo(s){' into ' + str(target_dir) if not args.dry_run else ''}"
          f"{' (dry run)' if args.dry_run else ''} — ~{planned_gb:.1f} GB on disk")
    print(f"weight source: {describe_mirror()}")
    if not args.dry_run:
        if free_gb >= 0:
            print(f"free space there: {free_gb:.1f} GB")
        if 0 <= free_gb < planned_gb:
            print("  WARNING: less free space than this download needs — it will fail midway.")
            print("  pick a smaller --tier (see --list) or free up space; re-running resumes.")

    for key in keys:                    # dedupe, keep order
        download(ENTRIES[key], args.quant, root, args.dry_run)
    if not args.dry_run:
        # the ~0.25 MB segmentation model powers background swap on EVERY engine
        # (including the CPU baseline) — fetched last so a failed big download
        # still leaves a working app
        if ensure_segmenter_weights():
            print("  person-segmentation model ready")
    print("\nall set — run:  python -m morphcast")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
