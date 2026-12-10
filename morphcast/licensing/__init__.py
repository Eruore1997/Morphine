"""Licensing — owner-signed, time-limited, device-bound license tokens.

Owner side (issuer/licensectl.py):
    keygen  → issuer keypair (private stays with you, public ships in the app)
    issue   → MC1.<payload>.<sig> token valid for --days/--hours, optionally
              hard-bound to one device id
    inspect → ledger: every key, its device, its heartbeat trail, its state
    revoke  → kill a leaked key via the shipped revocation list

App side:
    gate = build_default_gate()
    status = gate.evaluate()            # locked → app refuses to run
    gate.activate(token)                # paste a new key
    gate.export_audit(path)             # usage trail for the issuer

Pure stdlib (Ed25519 uses `cryptography` when present, else the bundled
RFC 8032 fallback).
"""

from .crypto import BACKEND
from .device import describe_device, device_id, machine_uid, normalize_device_id
from .gate import LICENSES_ENABLED, LicenseGate, LicenseStatus, build_default_gate, load_revoked
from .store import LicenseStore
from .tokens import LicenseError, issue_token, new_license_id, verify_token

__all__ = [
    "BACKEND",
    "LICENSES_ENABLED",
    "LicenseError",
    "LicenseGate",
    "LicenseStatus",
    "LicenseStore",
    "build_default_gate",
    "describe_device",
    "device_id",
    "issue_token",
    "load_revoked",
    "machine_uid",
    "new_license_id",
    "normalize_device_id",
    "verify_token",
]
