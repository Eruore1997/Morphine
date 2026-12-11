"""Pure-Python Ed25519 (RFC 8032) — dependency-free fallback.

Used only when the optional ``cryptography`` package is absent. Compact and
slow: signing ~1s (issuer CLI, rare), verifying ~0.1s (app startup and the
periodic license re-check) — both perfectly fine for licensing.

Correctness is cross-checked against the ``cryptography`` package and the
RFC 8032 test vector in ``tests/test_licensing.py``.
"""

from __future__ import annotations

import hashlib

_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)
_IDENT = (0, 1)


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P)
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _I) % _P
    if x % 2 != 0:
        x = _P - x
    return x


_By = (4 * pow(5, _P - 2, _P)) % _P
_B = (_xrecover(_By), _By)  # standard base point


def _on_curve(p: tuple[int, int]) -> bool:
    x, y = p
    return (-x * x + y * y - 1 - _D * x * x * y * y) % _P == 0


def _add(p: tuple[int, int], q: tuple[int, int]) -> tuple[int, int]:
    x1, y1 = p
    x2, y2 = q
    x3 = (x1 * y2 + x2 * y1) * pow(1 + _D * x1 * x2 * y1 * y2, _P - 2, _P)
    y3 = (y1 * y2 + x1 * x2) * pow(1 - _D * x1 * x2 * y1 * y2, _P - 2, _P)
    return (x3 % _P, y3 % _P)


def _mul(p: tuple[int, int], e: int) -> tuple[int, int]:
    result = _IDENT
    while e > 0:
        if e & 1:
            result = _add(result, p)
        p = _add(p, p)
        e >>= 1
    return result


def _encode_point(p: tuple[int, int]) -> bytes:
    x, y = p
    out = bytearray(y.to_bytes(32, "little"))
    out[31] = (out[31] & 0x7F) | ((x & 1) << 7)
    return bytes(out)


def _decode_point(s: bytes) -> tuple[int, int]:
    if len(s) != 32:
        raise ValueError("point encoding must be 32 bytes")
    y = int.from_bytes(s, "little") & ((1 << 255) - 1)
    sign = (s[31] >> 7) & 1
    if y >= _P:
        raise ValueError("y out of range")
    x = _xrecover(y)
    if x == 0 and sign == 1:
        raise ValueError("invalid point encoding")
    if (x & 1) != sign:
        x = _P - x
    p = (x, y)
    if not _on_curve(p):
        raise ValueError("point not on curve")
    return p


def _clamp(h: bytes) -> int:
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8      # clear the three lowest bits
    a |= 1 << 254            # set the highest valid bit
    return a


def public_from_seed(seed: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    h = _sha512(seed)
    return _encode_point(_mul(_B, _clamp(h)))


def sign(seed: bytes, msg: bytes) -> bytes:
    if len(seed) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    h = _sha512(seed)
    a = _clamp(h)
    pk = _encode_point(_mul(_B, a))
    r = int.from_bytes(_sha512(h[32:] + msg), "little") % _L
    r_point = _mul(_B, r)
    hram = int.from_bytes(_sha512(_encode_point(r_point) + pk + msg), "little") % _L
    s = (r + hram * a) % _L
    return _encode_point(r_point) + s.to_bytes(32, "little")


def verify(public: bytes, msg: bytes, signature: bytes) -> bool:
    if len(public) != 32 or len(signature) != 64:
        return False
    try:
        a_point = _decode_point(public)
        r_point = _decode_point(signature[:32])
    except ValueError:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    h = int.from_bytes(_sha512(signature[:32] + public + msg), "little") % _L
    # SB == R + hA
    return _mul(_B, s) == _add(r_point, _mul(a_point, h))
