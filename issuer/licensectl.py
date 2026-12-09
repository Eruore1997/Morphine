#!/usr/bin/env python3
"""Morphcast license issuer — OWNER-side tool. Keep this folder private.

You (the app owner) mint time-limited license keys and watch how each one is
used. Buyers paste the key into their Morphcast app; when the time you gave
runs out, the whole app locks until they paste a new key.

    python issuer/licensectl.py keygen              # once: create issuer keys
    python issuer/licensectl.py issue --days 30 --note "client A" --tier pro
    python issuer/licensectl.py issue --hours 2 --note "trial" --bind-device MCDEV-....
    python issuer/licensectl.py inspect             # ledger: every key + its device + status
    python issuer/licensectl.py revoke MC-7K3A-2Q9F # kill a leaked key
    python issuer/licensectl.py heartbeat audit.json  # import a customer's usage trail
    python issuer/licensectl.py device              # print THIS machine's device id

The private key never leaves issuer/private-key.json. The public half is
copied into morphcast/licensing/public_key.b64 and ships inside the app —
that is what makes forged keys impossible. issuer/.gitignore keeps the
private key and ledger out of git, so the repo is safe to push.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG_ROOT))

from morphcast.licensing import (  # noqa: E402
    BACKEND,
    LicenseGate,
    LicenseStore,
    device_id,
    issue_token,
    normalize_device_id,
)
from morphcast.licensing import crypto  # noqa: E402

ISSUER_DIR = Path(__file__).resolve().parent
PRIVATE_KEY = ISSUER_DIR / "private-key.json"
LEDGER = ISSUER_DIR / "ledger.json"
REVOKED_LOCAL = ISSUER_DIR / "revoked.json"
PACKAGE_PUBLIC = PKG_ROOT / "morphcast" / "licensing" / "public_key.b64"
PACKAGE_REVOKED = PKG_ROOT / "morphcast" / "licensing" / "revoked.json"


# ── small helpers ─────────────────────────────────────────────────────────
def _load_private_seed() -> bytes:
    if not PRIVATE_KEY.exists():
        sys.exit("no issuer key yet — run:  python issuer/licensectl.py keygen")
    data = json.loads(PRIVATE_KEY.read_text())
    seed = base64.urlsafe_b64decode(data["seed_b64"] + "=" * (-len(data["seed_b64"]) % 4))
    if len(seed) != 32:
        sys.exit("issuer key file is corrupt — restore it from backup or run keygen --force")
    return seed


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2))


def _ledger_entries() -> list[dict]:
    return _read_json(LEDGER, {"licenses": []}).get("licenses", [])


def _save_ledger(entries: list[dict]) -> None:
    _write_json(LEDGER, {"licenses": entries})


def _days_left(exp: int) -> str:
    left = exp - int(time.time())
    if left <= 0:
        return "EXPIRED"
    return f"{left // 86400}d {(left % 86400) // 3600}h left"


# ── commands ──────────────────────────────────────────────────────────────
def cmd_keygen(args: argparse.Namespace) -> int:
    if PRIVATE_KEY.exists() and not args.force:
        sys.exit(f"{PRIVATE_KEY.name} already exists — refusing to overwrite without --force "
                 "(keys issued by the old key stop validating)")
    seed = crypto.generate_seed()
    public = crypto.public_from_seed(seed)
    if not crypto.selftest(seed):
        sys.exit(f"ed25519 backend selftest FAILED ({BACKEND}) — not writing keys")
    PRIVATE_KEY.write_text(json.dumps({
        "kty": "MC-ED25519",
        "seed_b64": base64.urlsafe_b64encode(seed).decode(),
        "created": time.strftime("%Y-%m-%d"),
        "backend": BACKEND,
        "warning": "PRIVATE KEY — whoever holds this mints licenses. Back it up, never push it.",
    }, indent=2))
    try:
        PRIVATE_KEY.chmod(0o600)
    except OSError:
        pass
    PACKAGE_PUBLIC.write_text(base64.urlsafe_b64encode(public).decode() + "\n")
    print(f"issuer keypair created ({BACKEND} ed25519, selftest OK)")
    print(f"  private : {PRIVATE_KEY}   ← back this up, never share/push it")
    print(f"  public  : {PACKAGE_PUBLIC} ← ships inside the app")
    print("\nnext:  python issuer/licensectl.py issue --days 30 --note \"my dev machine\"")
    return 0


def cmd_issue(args: argparse.Namespace) -> int:
    seed = _load_private_seed()
    token, payload = issue_token(
        seed,
        days=args.days, hours=args.hours, note=args.note, tier=args.tier,
        device=normalize_device_id(args.bind_device) if args.bind_device else "",
        features=[f.strip() for f in args.features.split(",") if f.strip()],
    )
    entries = _ledger_entries()
    entries.append({
        "lic": payload["lic"], "sub": payload["sub"], "tier": payload["tier"],
        "iat": payload["iat"], "exp": payload["exp"],
        "dev": payload["dev"], "feat": payload["feat"],
        "status": "issued", "created": time.strftime("%Y-%m-%d %H:%M"),
        "seen": {},
    })
    _save_ledger(entries)
    print("=" * 72)
    print("LICENSE KEY — paste the whole line into the app (LICENSE panel or --activate)")
    print(token)
    print("=" * 72)
    print(f"  license {payload['lic']} · tier {payload['tier']} · valid for "
          f"{args.days or 0}d {args.hours or 0}h · expires "
          f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(payload['exp']))}")
    print(f"  binding : {'HARD-BOUND to ' + payload['dev'] if payload['dev'] else 'soft (binds to the first device that activates it)'}")
    print("  recorded in issuer/ledger.json — `inspect` to watch it")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    entries = _ledger_entries()
    revoked = {r.get("lic") for r in _read_json(REVOKED_LOCAL, {"licenses": []}).get("licenses", [])}
    if not entries:
        print("no licenses issued yet — `issue` one first")
        return 0
    now = int(time.time())
    print(f"{'license':<13}{'tier':<9}{'note':<18}{'expires':<18}{'status':<24}device / seen")
    print("─" * 100)
    for e in entries:
        if e["lic"] in revoked or e.get("status") == "revoked":
            status = "REVOKED"
        elif now >= e["exp"]:
            status = "expired"
        else:
            status = _days_left(e["exp"])
        bound = e.get("dev") or "soft-bound"
        seen = ", ".join(f"{dev[-13:]}@{time.strftime('%m-%d %H:%M', time.localtime(info.get('last_seen', 0)))}"
                         for dev, info in (e.get("seen") or {}).items()) or "no heartbeats yet"
        note = (e.get("sub") or "")[:17]
        print(f"{e['lic']:<13}{e.get('tier', ''):<9}{note:<18}"
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(e['exp'])):<18}{status:<24}{bound}")
        print(f"{'':<91}↳ {seen}")
    print("─" * 100)
    print(f"{len(entries)} license(s) in {LEDGER.name} · revoked list: {REVOKED_LOCAL.name} → ships as "
          f"morphcast/licensing/revoked.json")
    return 0


def cmd_revoke(args: argparse.Namespace) -> int:
    entries = _ledger_entries()
    entry = next((e for e in entries if e["lic"] == args.license_id), None)
    if entry is None:
        sys.exit(f"license {args.license_id} is not in the ledger")
    entry["status"] = "revoked"
    _save_ledger(entries)
    local = _read_json(REVOKED_LOCAL, {"licenses": []})
    ids = [r.get("lic") for r in local.get("licenses", [])]
    if entry["lic"] not in ids:
        local.setdefault("licenses", []).append(
            {"lic": entry["lic"], "revoked_at": int(time.time()), "note": entry.get("sub", "")})
    _write_json(REVOKED_LOCAL, local)
    PACKAGE_REVOKED.write_text(json.dumps(local, indent=2) + "\n")
    print(f"revoked {entry['lic']} — it locks on the user's next app start / 30s re-check")
    print(f"updated the shipped copy too: {PACKAGE_REVOKED.relative_to(PKG_ROOT)}")
    print("ship that file with your next app update (it is already updated in this build)")
    return 0


def cmd_heartbeat(args: argparse.Namespace) -> int:
    """Import a customer's audit bundle into the ledger (observation)."""
    bundle = _read_json(Path(args.audit_file), None)
    if not isinstance(bundle, dict):
        sys.exit(f"could not read audit bundle: {args.audit_file}")
    activation = bundle.get("activation") or {}
    lic = activation.get("lic")
    if not lic:
        sys.exit("audit bundle has no activation record — ask for --export-audit output")
    chain_ok = bundle.get("chain_ok", None)
    entries = _ledger_entries()
    entry = next((e for e in entries if e["lic"] == lic), None)
    if entry is None:
        sys.exit(f"license {lic} is unknown (not in your ledger) — possible forged key")
    device = (bundle.get("device") or {}).get("device_id", "?")
    seen = entry.setdefault("seen", {})
    dev = seen.setdefault(device, {"count": 0, "first_seen": bundle.get("exported_at")})
    dev["count"] = int(dev.get("count", 0)) + len(bundle.get("heartbeats", []))
    dev["last_seen"] = max(int(dev.get("last_seen", 0)),
                           int(max((b.get("ts", 0) for b in bundle.get("heartbeats", [])), default=0)))
    _save_ledger(entries)
    print(f"imported trail for {lic} from device {device} ({dev['count']} heartbeat entries)")
    if chain_ok is False:
        print("⚠ heartbeat chain FAILED verification — the trail was edited on the way here")
    others = [d for d in seen if d != device]
    if others:
        print(f"⚠ this license ALSO saw devices: {', '.join(others)} — one key, several machines → revoke it")
    return 0


def cmd_device(args: argparse.Namespace) -> int:
    print(f"this machine's device id: {device_id()}")
    print("bind a key to it with:  python issuer/licensectl.py issue --days 30 --bind-device <that id>")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    """Show what a license key contains WITHOUT trusting it (owner convenience)."""
    gate = LicenseGate(public_key=crypto.public_from_seed(_load_private_seed()))
    status = gate.evaluate()
    print(f"this machine: {status.device_id}")
    print(f"license here: {status.state}"
          + (f" ({status.reason})" if status.reason else "")
          + (f" · {status.license_id} · {status.remaining_text()}" if status.license_id else ""))
    return 0 if status.active else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="licensectl", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("keygen", help="create the issuer keypair (once)")
    p.add_argument("--force", action="store_true", help="overwrite an existing issuer key")
    p.set_defaults(fn=cmd_keygen)

    p = sub.add_parser("issue", help="mint a license key")
    p.add_argument("--days", type=float, default=0, help="validity in days (e.g. 30)")
    p.add_argument("--hours", type=float, default=0, help="validity in hours (e.g. 2, trials)")
    p.add_argument("--note", default="", help="free-text: who/what it is for")
    p.add_argument("--tier", default="standard", choices=["standard", "pro", "studio"])
    p.add_argument("--bind-device", default="", metavar="MCDEV-…",
                   help="hard-bind the key to one device id (recommended against sharing)")
    p.add_argument("--features", default="all", help="comma list, e.g. transform,lipsync")
    p.set_defaults(fn=cmd_issue)

    p = sub.add_parser("inspect", help="ledger: every key, device, status")
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("revoke", help="revoke a leaked license id")
    p.add_argument("license_id", metavar="MC-XXXX-XXXX")
    p.set_defaults(fn=cmd_revoke)

    p = sub.add_parser("heartbeat", help="import a customer's audit trail (observation)")
    p.add_argument("audit_file", metavar="AUDIT.json")
    p.set_defaults(fn=cmd_heartbeat)

    p = sub.add_parser("device", help="print this machine's device id")
    p.set_defaults(fn=cmd_device)

    p = sub.add_parser("status", help="license state of THIS machine")
    p.set_defaults(fn=cmd_status)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
