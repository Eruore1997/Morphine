"""Ed25519 backend selection for license tokens.

Prefers the fast ``cryptography`` package when installed; falls back to the
pure-Python RFC 8032 implementation (``_ed25519_ref``) so licensing works on
a bare Python install. Keys are plain 32-byte seeds — the same format every
Ed25519 library uses, so they can be moved between tools freely.
"""

from __future__ import annotations

import os
import secrets

try:  # optional accelerator
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )

    _HAVE_CRYPTOGRAPHY = True
except Exception:  # noqa: BLE001 — optional dependency
    _HAVE_CRYPTOGRAPHY = False

from . import _ed25519_ref

BACKEND = "cryptography" if _HAVE_CRYPTOGRAPHY else "pure-python"


def generate_seed() -> bytes:
    """Fresh 32-byte private key seed (CSPRNG)."""
    return secrets.token_bytes(32)


def public_from_seed(seed: bytes) -> bytes:
    """32-byte public key derived from a private seed."""
    if _HAVE_CRYPTOGRAPHY:
        key = Ed25519PrivateKey.from_private_bytes(seed)
        return key.public_key().public_bytes_raw()
    return _ed25519_ref.public_from_seed(seed)


def sign(seed: bytes, message: bytes) -> bytes:
    """64-byte Ed25519 signature over ``message``."""
    if _HAVE_CRYPTOGRAPHY:
        return Ed25519PrivateKey.from_private_bytes(seed).sign(message)
    return _ed25519_ref.sign(seed, message)


def verify(public: bytes, message: bytes, signature: bytes) -> bool:
    """True when ``signature`` is a valid Ed25519 signature by ``public``."""
    if _HAVE_CRYPTOGRAPHY:
        try:
            Ed25519PublicKey.from_public_bytes(public).verify(signature, message)
            return True
        except (InvalidSignature, ValueError):
            return False
    return _ed25519_ref.verify(public, message, signature)


def selftest(seed: bytes | None = None) -> bool:
    """Round-trip sanity check (used by licensectl keygen)."""
    seed = seed or generate_seed()
    pub = public_from_seed(seed)
    sig = sign(seed, b"morphcast")
    return verify(pub, b"morphcast", sig) and not verify(pub, b"morphcast-x", sig)
