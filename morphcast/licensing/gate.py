"""License gate — decides whether the whole app runs or locks.

The contract every entry point (GUI, CLI, headless) follows:

    gate = build_default_gate()
    status = gate.evaluate()
    if status.state != "active":   # locked → refuse to run, ask for a key

Re-evaluate periodically while running: the moment the license expires
mid-session the gate flips to ``locked`` and the caller stops the pipeline
and shows the lock screen / prompts for a new key.

Lock reasons (stable codes, safe to switch on):

    not_configured  app build has no issuer public key baked in (owner must
                    run issuer/licensectl.py keygen once)
    missing         no license activated on this machine yet
    malformed       pasted key is not an MC1 token
    bad_signature   key was not signed by this app's issuer key (forged copy)
    expired         validity window from the issuer has passed  ← time lock
    wrong_device    license is hard-bound to (or activated on) another device
    revoked         issuer revoked this license id (updated revoked.json)
    clock_rollback  system clock moved backwards >24h past the newest time the
                    app ever saw — classic tamper to dodge the expiry
    tampered        local activation record was edited/copied
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import crypto
from .device import describe_device, device_id, normalize_device_id
from .store import LicenseStore
from .tokens import LicenseError, TOKEN_PREFIX, verify_token

ROLLBACK_TOLERANCE_S = 86_400      # 24h of NTP drift allowance
HEARTBEAT_POST_GAP_S = 3_600       # online heartbeat at most once an hour

# ── master switch ──────────────────────────────────────────────────────
# LAUNCH SWITCH — flip to True when it's time to sell.
#
# False (test build): every entry point (GUI / CLI / headless) sees an
# always-active status, so the app runs fully unlocked with no license key.
# The activation machinery (--activate, --license-status, issuer/licensectl.py)
# stays fully functional either way, so re-enabling for launch is a one-line
# change plus a rebuild via scripts/build_dist.py.
LICENSES_ENABLED = False


def _open_status(device: str) -> LicenseStatus:
    """Always-active status used while license enforcement is off."""
    return LicenseStatus(
        state="active",
        reason="licensing_disabled",
        detail="license enforcement is OFF in this test build — set "
               "LICENSES_ENABLED = True in morphcast/licensing/gate.py for launch",
        license_id="TESTBUILD-OPEN",
        tier="open",
        features=["all"],
        device_id=device,
        bound="",
        expires_at=0.0,
        remaining_seconds=0.0,
    )


@dataclass
class LicenseStatus:
    state: str                      # "active" | "locked" | "missing"
    reason: str = ""
    detail: str = ""
    license_id: str = ""
    tier: str = ""
    features: list[str] = field(default_factory=list)
    device_id: str = ""
    bound: str = ""                 # "hard" (signed at issue) | "soft" (first run) | ""
    expires_at: float = 0.0
    remaining_seconds: float = 0.0

    @property
    def active(self) -> bool:
        return self.state == "active"

    @property
    def locked(self) -> bool:
        return self.state in ("locked", "missing")

    @property
    def valid_until_text(self) -> str:
        """Human 'valid until' stamp for status lines.

        ``expires_at == 0`` means NO expiry (the open test build, or an
        intentionally unbounded key) — it must never be formatted through
        ``time.localtime(0)``, which printed as "1969-12-31" and made every
        test build look expired on the installer screen.
        """
        if not self.expires_at:
            return "no expiry (open test build)"
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(self.expires_at))

    def remaining_text(self) -> str:
        if not self.expires_at:
            return ""
        left = self.remaining_seconds
        if left <= 0:
            return "expired"
        days, hours = int(left // 86400), int(left % 86400 // 3600)
        if days >= 1:
            return f"{days}d {hours}h left"
        minutes = int(left % 3600 // 60)
        return f"{hours}h {minutes}m left"


class LicenseGate:
    """Verifies tokens, binds devices, enforces the time window, and keeps
    the heartbeat trail the issuer can observe."""

    def __init__(self, public_key: bytes | None = None, store: LicenseStore | None = None,
                 revoked_ids: set[str] | None = None, device: str | None = None,
                 heartbeat_url: str = "", clock: Callable[[], float] = time.time) -> None:
        self.public_key = public_key
        self.store = store or LicenseStore()
        self.revoked_ids = set(revoked_ids or ())
        self.device = normalize_device_id(device) if device else device_id()
        self.heartbeat_url = heartbeat_url
        self.clock = clock
        self._last_post = 0.0

    # ── helpers ──────────────────────────────────────────────────
    def _locked(self, reason: str, detail: str = "") -> LicenseStatus:
        state = self.store.read()
        if state:
            beats = state.get("heartbeats", [])
            last = beats[-1] if beats else None
            if not (last and last.get("event") == "locked"
                    and last.get("detail", {}).get("reason") == reason):
                self.store.add_heartbeat(state, "locked", {"reason": reason})
                self.store.write(state)
                self._post_heartbeat(state)
        return LicenseStatus(state="locked", reason=reason, detail=detail,
                             device_id=self.device)

    def _describe(self, payload: dict[str, Any], state: dict[str, Any]) -> LicenseStatus:
        now = self.clock()
        exp = float(payload["exp"])
        return LicenseStatus(
            state="active",
            license_id=payload["lic"],
            tier=str(payload.get("tier", "")),
            features=list(payload.get("feat", [])),
            device_id=self.device,
            bound="hard" if payload.get("dev") else "soft",
            expires_at=exp,
            remaining_seconds=exp - now,
        )

    # ── actions ──────────────────────────────────────────────────
    def activate(self, token: str) -> LicenseStatus:
        """Verify and store a freshly pasted license key."""
        if not LICENSES_ENABLED:
            return _open_status(self.device)
        if self.public_key is None:
            return self._locked("not_configured",
                                "no issuer public key in this build — run issuer/licensectl.py keygen once")
        try:
            payload = verify_token(token, self.public_key)
        except LicenseError as exc:
            return self._locked(exc.reason, exc.detail)

        if payload["lic"] in self.revoked_ids:
            return self._locked("revoked", f"license {payload['lic']} was revoked by the issuer")

        if payload.get("dev") and normalize_device_id(payload["dev"]) != self.device:
            return self._locked(
                "wrong_device",
                f"this license is hard-bound to device {normalize_device_id(payload['dev'])}, "
                f"but this machine is {self.device} — send the issuer your device id to get a key for it")

        exp = float(payload["exp"])
        if self.clock() >= exp:
            return self._locked("expired",
                                f"license {payload['lic']} ran out at "
                                f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(exp))} — paste a new license key")

        state = self.store.read()
        state["token"] = token.strip()
        state["activation"] = self.store.make_activation(payload, self.device)
        self.store.note_seen(state, self.clock())
        self.store.add_heartbeat(state, "activate",
                                 {"lic": payload["lic"], "tier": payload.get("tier", "")})
        self.store.write(state)
        self._post_heartbeat(state)
        status = self._describe(payload, state)
        status.detail = "license activated and bound to this device"
        return status

    def evaluate(self, now: float | None = None) -> LicenseStatus:
        """Full check: signature → revocation → device → time → clock guard."""
        if not LICENSES_ENABLED:
            return _open_status(self.device)
        if self.public_key is None:
            return self._locked("not_configured",
                                "no issuer public key in this build — run issuer/licensectl.py keygen once")
        now = float(now if now is not None else self.clock())
        state = self.store.read()
        token = str(state.get("token", ""))
        if not token:
            return LicenseStatus(state="missing", reason="missing",
                                 detail="no license activated on this machine yet — paste a license key",
                                 device_id=self.device)
        try:
            payload = verify_token(token, self.public_key)
        except LicenseError as exc:
            return self._locked(exc.reason, exc.detail)

        if payload["lic"] in self.revoked_ids:
            return self._locked("revoked", f"license {payload['lic']} was revoked by the issuer")

        # hard binding (signed into the token) and soft binding (first
        # activation receipt) must both agree with THIS machine
        if payload.get("dev") and normalize_device_id(payload["dev"]) != self.device:
            return self._locked("wrong_device",
                                f"license is hard-bound to another device ({normalize_device_id(payload['dev'])})")
        activation = state.get("activation") or {}
        if activation.get("device") != self.device:
            return self._locked("wrong_device",
                                "activation record belongs to another device — licenses are one device at a time")
        if not self.store.receipt_ok(activation):
            return self._locked("tampered", "activation record was modified — activate the license again")

        exp = float(payload["exp"])
        if now >= exp:
            return self._locked("expired",
                                f"license {payload['lic']} ran out at {time.strftime('%Y-%m-%d %H:%M', time.localtime(exp))} — paste a new license key")

        max_seen = self.store.note_seen(state, now)
        if max_seen - now > ROLLBACK_TOLERANCE_S:
            return self._locked("clock_rollback",
                                "system clock jumped backwards — set the correct date/time and activate again")

        # trail a "run" beat at most every 5 minutes (the file stays small)
        beats = state.get("heartbeats", [])
        last_run = next((b for b in reversed(beats) if b.get("event") == "run"), None)
        if last_run is None or now - last_run.get("ts", 0) >= 300:
            self.store.add_heartbeat(state, "run", {"lic": payload["lic"]})
        self.store.write(state)
        self._post_heartbeat(state)
        return self._describe(payload, state)

    # ── observation: online heartbeat (optional, best-effort) ────
    def _post_heartbeat(self, state: dict[str, Any]) -> None:
        """POST the trail to the issuer's endpoint when configured online.

        Never blocks the pipeline: 2s timeout, all errors swallowed. When
        Morphcast gets its cloud-hosted phase this is what upgrades the
        offline "one device" deterrent into live concurrent-use detection.
        """
        if not self.heartbeat_url:
            return
        now = self.clock()
        if now - self._last_post < HEARTBEAT_POST_GAP_S:
            return
        self._last_post = now
        try:
            bundle = self.store.audit_bundle(state, describe_device())
            request = urllib.request.Request(
                self.heartbeat_url,
                data=json.dumps(bundle).encode(),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(request, timeout=2)
        except Exception:  # noqa: BLE001 — offline is fine, trail stays local
            pass

    # ── audit export ─────────────────────────────────────────────────
    def export_audit(self, path: str | Path) -> Path:
        """Write the usage trail to a JSON file the issuer can read."""
        state = self.store.read()
        bundle = self.store.audit_bundle(state, describe_device())
        bundle["chain_ok"] = self.store.verify_chain(state.get("heartbeats", []))
        out = Path(path)
        out.write_text(json.dumps(bundle, indent=2))
        return out


# ── package assets ────────────────────────────────────────────────────
def package_asset(name: str) -> Path:
    return Path(__file__).resolve().parent / name


def load_revoked(path: Path | None = None) -> set[str]:
    """Load the shipped revocation list ({licenses:[{lic,...}]} or a plain list)."""
    path = path or package_asset("revoked.json")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return set()
    items = data.get("licenses", data) if isinstance(data, dict) else data
    out = set()
    for item in items or []:
        if isinstance(item, dict):
            if item.get("lic"):
                out.add(str(item["lic"]))
        elif item:
            out.add(str(item))
    return out


def build_default_gate(heartbeat_url: str = "") -> LicenseGate:
    """Gate wired to the key shipped inside the app package."""
    key_path = package_asset("public_key.b64")
    public_key: bytes | None = None
    try:
        text = key_path.read_text().strip()
        import base64

        if text:
            public_key = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
            if len(public_key) != 32:
                public_key = None
    except (OSError, ValueError):
        public_key = None
    return LicenseGate(public_key=public_key,
                       revoked_ids=load_revoked(),
                       heartbeat_url=heartbeat_url or None)
