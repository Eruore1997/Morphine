"""Local license state — activation record, clock guard, heartbeat trail.

Everything lives in ``~/.morphcast/license_state.json`` (override the folder
with ``MORPHCAST_STATE_DIR``, e.g. in tests).

Three things are stored:

  * activation  — which license id activated on this machine and when, plus
                  a checksum receipt binding the record to the token signature
                  and this device (a state file copied to another machine or
                  casually edited stops matching);
  * max_seen    — the newest wall-clock the app ever observed, so turning the
                  system clock backwards to dodge an expiry gets caught;
  * heartbeats  — a small append-only, chain-hashed trail (activate / run /
                  locked events). It is the audit trail the license issuer can
                  request (``--export-audit``) or receive via heartbeat URL to
                  observe that one license = one device.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any

HEARTBEAT_CAP = 500


def state_dir() -> Path:
    override = os.environ.get("MORPHCAST_STATE_DIR", "").strip()
    path = Path(override) if override else Path.home() / ".morphcast"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _receipt(activation: dict[str, Any]) -> str:
    """Checksum over the binding fields (tamper-evident, not secret)."""
    msg = f"{activation.get('lic')}|{activation.get('iat')}|{activation.get('device')}"
    return hashlib.sha256(msg.encode()).hexdigest()[:32]


class LicenseStore:
    """Reads/writes the local license state file."""

    def __init__(self, directory: Path | None = None) -> None:
        self._dir = Path(directory) if directory else state_dir()
        self._dir.mkdir(parents=True, exist_ok=True)
        self.path = self._dir / "license_state.json"

    def read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def write(self, state: dict[str, Any]) -> None:
        self.path.write_text(json.dumps(state, indent=2))
        try:  # best effort: keep it owner-readable only
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    # ── activation ───────────────────────────────────────────────
    def make_activation(self, payload: dict[str, Any], device: str) -> dict[str, Any]:
        activation = {
            "lic": payload["lic"],
            "iat": payload["iat"],
            "exp": payload["exp"],
            "device": device,
            "activated_at": int(time.time()),
        }
        activation["receipt"] = _receipt(activation)
        return activation

    def receipt_ok(self, activation: dict[str, Any]) -> bool:
        return _receipt(activation) == activation.get("receipt")

    # ── clock-rollback guard ─────────────────────────────────────
    def note_seen(self, state: dict[str, Any], now: float | None = None) -> float:
        now = float(now if now is not None else time.time())
        state["max_seen"] = max(float(state.get("max_seen", 0.0)), now)
        return state["max_seen"]

    # ── heartbeat trail (observation / audit) ────────────────────
    def add_heartbeat(self, state: dict[str, Any], event: str, detail: dict[str, Any] | None = None) -> None:
        beats: list[dict[str, Any]] = list(state.get("heartbeats", []))
        prev = beats[-1]["hash"] if beats else ""
        entry: dict[str, Any] = {
            "ts": int(time.time()),
            "event": event,
            "detail": detail or {},
            "prev": prev,
        }
        entry["hash"] = hashlib.sha256(
            f"{prev}|{entry['ts']}|{entry['event']}|{json.dumps(entry['detail'], sort_keys=True)}".encode()
        ).hexdigest()[:32]
        beats.append(entry)
        state["heartbeats"] = beats[-HEARTBEAT_CAP:]

    def audit_bundle(self, state: dict[str, Any], device: dict[str, str]) -> dict[str, Any]:
        """Everything the issuer needs to observe this license's usage."""
        return {
            "exported_at": int(time.time()),
            "device": device,
            "activation": state.get("activation"),
            "max_seen": state.get("max_seen"),
            "heartbeats": state.get("heartbeats", []),
        }

    def verify_chain(self, heartbeats: list[dict[str, Any]]) -> bool:
        """True when the heartbeat chain is intact (no deleted/reordered entries)."""
        prev = ""
        for entry in heartbeats:
            expected = hashlib.sha256(
                f"{prev}|{entry.get('ts')}|{entry.get('event')}|{json.dumps(entry.get('detail', {}), sort_keys=True)}".encode()
            ).hexdigest()[:32]
            if entry.get("prev") != prev or entry.get("hash") != expected:
                return False
            prev = entry["hash"]
        return True
