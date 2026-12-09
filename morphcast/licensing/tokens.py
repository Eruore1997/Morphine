"""License tokens — owner-signed, time-limited, optionally device-bound.

Token format (compact enough to paste into the app):

    MC1.<base64url(payload JSON)>.<base64url(signature)>

Payload fields:

    lic   license id, e.g. "MC-7K3A-2Q9F"
    sub   free-text note of who/what it was issued for
    tier  "standard" | "pro" | "studio" (informational, for UI gating)
    iat   issued-at, unix seconds
    exp   expires-at, unix seconds  ← the time lock; the app locks on expiry
    dev   device id the license is hard-bound to ("" = binds on first run)
    feat  feature flags list, e.g. ["all"] / ["transform","lipsync"]

The signature is Ed25519 by the issuer key whose public half ships inside
the app (``public_key.b64``). Nobody can mint or extend a token without the
issuer's private key — not even by editing the payload.
"""

from __future__ import annotations

import base64
import json
import secrets
import time
from typing import Any

from . import crypto

TOKEN_PREFIX = "MC1"
_ID_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no I/L/O/0/1 look-alikes
_DEFAULT_FEATURES = ["all"]


class LicenseError(Exception):
    """Invalid or unacceptable license token. ``reason`` is a stable code."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail or reason


def _b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def new_license_id() -> str:
    body = "".join(secrets.choice(_ID_ALPHABET) for _ in range(8))
    return f"MC-{body[:4]}-{body[4:]}"


def issue_token(private_seed: bytes, *, days: float | None = None, hours: float | None = None,
                note: str = "", tier: str = "standard", device: str = "",
                features: list[str] | None = None, license_id: str | None = None,
                issued_at: float | None = None) -> tuple[str, dict[str, Any]]:
    """Sign a new license token. Exactly one of days/hours (or both) sets validity."""
    now = float(issued_at if issued_at is not None else time.time())
    total_seconds = (float(days or 0) * 86400.0) + (float(hours or 0) * 3600.0)
    if total_seconds <= 0:
        raise ValueError("license needs a validity: pass --days and/or --hours")
    payload: dict[str, Any] = {
        "lic": license_id or new_license_id(),
        "sub": str(note),
        "tier": str(tier),
        "iat": int(now),
        "exp": int(now + total_seconds),
        "dev": str(device or ""),
        "feat": list(features or _DEFAULT_FEATURES),
    }
    body = _b64e(json.dumps(payload, separators=(",", ":")).encode())
    sig = crypto.sign(private_seed, f"{TOKEN_PREFIX}.{body}".encode())
    return f"{TOKEN_PREFIX}.{body}.{_b64e(sig)}", payload


def verify_token(token: str, public_key: bytes) -> dict[str, Any]:
    """Verify signature + expiry shape; returns the payload dict.

    Raises :class:`LicenseError` with reason ``malformed`` / ``bad_signature``.
    Expiry itself is checked by the gate (so tests can inject ``now``).
    """
    token = (token or "").strip().replace("\n", "").replace("\r", "")
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != TOKEN_PREFIX:
        raise LicenseError("malformed", "license keys look like MC1.<payload>.<signature> — paste the whole key")
    try:
        payload = json.loads(_b64d(parts[1]))
        sig = _b64d(parts[2])
    except Exception as exc:  # noqa: BLE001
        raise LicenseError("malformed", f"could not decode license payload: {exc}") from exc
    if not isinstance(payload, dict) or not all(k in payload for k in ("lic", "iat", "exp")):
        raise LicenseError("malformed", "license payload is missing required fields")
    if not crypto.verify(public_key, f"{TOKEN_PREFIX}.{parts[1]}".encode(), sig):
        raise LicenseError("bad_signature", "this license was not signed by the issuer key baked into this app")
    return payload


def read_public_key(path: Any) -> bytes:
    """Load a 32-byte public key from a base64 text file."""
    text = path.read_text().strip()
    pad = "=" * (-len(text) % 4)
    key = base64.urlsafe_b64decode(text + pad)
    if len(key) != 32:
        raise ValueError(f"public key must be 32 bytes, got {len(key)}")
    return key
