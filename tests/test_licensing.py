"""License system tests — crypto, time lock, device binding, tamper paths.

Runs fully offline with temp state dirs and injected device ids/clocks.
"""

from __future__ import annotations

import base64
import os
import time

import pytest

from morphcast.licensing import (
    LicenseGate,
    LicenseStore,
    device_id,
    issue_token,
    verify_token,
)
from morphcast.licensing import crypto, tokens
from morphcast.licensing._ed25519_ref import public_from_seed as ref_public_from_seed
from morphcast.licensing._ed25519_ref import sign as ref_sign
from morphcast.licensing._ed25519_ref import verify as ref_verify

NOW = 1_800_000_000.0  # fixed epoch so time-lock tests are deterministic


@pytest.fixture()
def keys():
    seed = crypto.generate_seed()
    return seed, crypto.public_from_seed(seed)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("MORPHCAST_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("MORPHCAST_DEVICE_ID", "MCDEV-AAAA-BBBB-CCCC-DDDD")
    return tmp_path


@pytest.fixture(autouse=True)
def _force_enforcement(monkeypatch):
    """These tests exercise the enforcement logic itself (locks, expiry,
    tamper paths), independent of where the shipped test-build master
    switch (LICENSES_ENABLED) currently stands."""
    from morphcast.licensing import gate as gate_module
    monkeypatch.setattr(gate_module, "LICENSES_ENABLED", True)


def make_gate(public_key, *, now=None, revoked=None, device=None, store=None):
    return LicenseGate(
        public_key=public_key,
        store=store or LicenseStore(),
        revoked_ids=revoked or set(),
        device=device,
        clock=(lambda: now) if now is not None else time.time,
    )


# ── crypto backend ────────────────────────────────────────────────────────
def test_rfc8032_vector():
    """RFC 8032 test 1: fixed seed, empty message, published signature."""
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    public = ref_public_from_seed(seed)
    sig = ref_sign(seed, b"")
    assert ref_verify(public, b"", sig)
    # deterministic — must equal the RFC 8032 published signature
    assert sig.hex() == (
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )


def test_cross_backend(keys):
    """Pure-python and cryptography implementations agree in both directions."""
    seed, public = keys
    msg = b"morphcast license payload"
    if crypto.BACKEND == "cryptography":
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        lib_sig = Ed25519PrivateKey.from_private_bytes(seed).sign(msg)
        assert ref_verify(public, msg, lib_sig), "pure-python must verify cryptography signatures"
        ref_sig = ref_sign(seed, msg)
        assert crypto.verify(public, msg, ref_sig), "cryptography must verify pure-python signatures"
    else:
        assert crypto.verify(public, msg, ref_sign(seed, msg))


def test_keygen_selftest():
    assert crypto.selftest()


# ── tokens ────────────────────────────────────────────────────────────────
def test_issue_and_verify_roundtrip(keys):
    seed, public = keys
    token, payload = issue_token(seed, days=30, note="client A", tier="pro")
    assert token.startswith("MC1.")
    assert payload["exp"] - payload["iat"] == 30 * 86400
    assert verify_token(token, public)["lic"] == payload["lic"]


def test_hours_licenses(keys):
    seed, _ = keys
    token, payload = issue_token(seed, hours=2)
    assert payload["exp"] - payload["iat"] == 2 * 3600


def test_no_validity_rejected(keys):
    seed, _ = keys
    with pytest.raises(ValueError):
        issue_token(seed)


def test_tampered_payload_rejected(keys):
    seed, public = keys
    token, _ = issue_token(seed, days=30)
    head, body, sig = token.split(".")
    import json

    payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    payload["exp"] = payload["exp"] + 86_400 * 100  # extend validity
    forged_body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    with pytest.raises(tokens.LicenseError) as err:
        verify_token(f"{head}.{forged_body}.{sig}", public)
    assert err.value.reason == "bad_signature"


def test_garbage_tokens(keys):
    _, public = keys
    for bad in ("", "hello world", "MC1.abc", "XX1.a.b", "MC1.!!!.???"):
        with pytest.raises(tokens.LicenseError):
            verify_token(bad, public)


def test_wrong_issuer_key(keys):
    seed, public = keys
    other = crypto.generate_seed()
    token, _ = issue_token(other, days=5)
    with pytest.raises(tokens.LicenseError) as err:
        verify_token(token, public)
    assert err.value.reason == "bad_signature"


# ── gate: activation + time lock ──────────────────────────────────────
def test_missing_then_activate_then_active(keys, env):
    seed, public = keys
    gate = make_gate(public, now=NOW)
    assert gate.evaluate().state == "missing"

    token, _ = issue_token(seed, days=14, issued_at=NOW)
    status = gate.activate(token)
    assert status.active
    assert status.remaining_seconds == pytest.approx(14 * 86400, abs=1)
    assert status.remaining_text().startswith("14d")
    assert gate.evaluate().active


def test_expired_license_locks(keys, env):
    seed, public = keys
    token, payload = issue_token(seed, days=7, issued_at=NOW - 8 * 86400)
    gate = make_gate(public, now=NOW)
    status = gate.activate(token)
    assert status.reason == "expired"          # activation refuses outright
    gate2 = make_gate(public, now=NOW - 7.5 * 86400)  # was valid mid-run…
    gate2.activate(token)
    gate3 = make_gate(public, now=NOW)         # …then the clock crosses exp
    assert gate3.evaluate().reason == "expired"

def test_expiry_set_by_the_issuer_not_the_user(keys, env):
    """Editing nothing: validity is exactly what the issuer signed."""
    seed, public = keys
    token, payload = issue_token(seed, hours=1)
    gate = make_gate(public, now=payload["iat"] + 59 * 60)
    assert gate.activate(token).active
    gate_end = make_gate(public, now=payload["iat"] + 61 * 60)
    assert gate_end.evaluate().reason == "expired"


# ── gate: device binding (one device at a time) ───────────────────────
def test_hard_bound_token_rejects_other_device(keys, env):
    seed, public = keys
    token, payload = issue_token(seed, days=5, device="MCDEV-9999-8888-7777-6666")
    gate = make_gate(public, now=NOW, device="MCDEV-AAAA-BBBB-CCCC-DDDD")
    status = gate.activate(token)
    assert status.reason == "wrong_device"
    assert payload["dev"].startswith("MCDEV-9999")


def test_copied_state_file_rejected_on_other_device(keys, env, tmp_path, monkeypatch):
    """Copy the whole state folder to machine B → still locked."""
    seed, public = keys
    token, _ = issue_token(seed, days=5, issued_at=NOW)  # soft-bound
    gate_a = make_gate(public, now=NOW, device="MCDEV-AAAA-BBBB-CCCC-DDDD")
    assert gate_a.activate(token).active

    # machine B: same state dir, different device id
    monkeypatch.setenv("MORPHCAST_DEVICE_ID", "MCDEV-1234-5678-90AB-CDEF")
    gate_b = make_gate(public, now=NOW, device="MCDEV-1234-5678-90AB-CDEF")
    status = gate_b.evaluate()
    assert status.reason == "wrong_device"


def test_device_id_format():
    assert device_id().startswith("MCDEV-")
    assert len(device_id().replace("MCDEV-", "").replace("-", "")) == 16


# ── gate: clock rollback + revocation ────────────────────────────────
def test_clock_rollback_detected(keys, env):
    seed, public = keys
    token, _ = issue_token(seed, days=100)
    gate = make_gate(public, now=NOW)
    assert gate.activate(token).active
    # attacker sets the machine clock back 5 days
    gate_past = make_gate(public, now=NOW - 5 * 86400)
    assert gate_past.evaluate().reason == "clock_rollback"
    # but normal NTP drift (hours) is tolerated
    gate_small = make_gate(public, now=NOW - 3600 * 2)
    assert gate_small.evaluate().active


def test_revoked_license_locks(keys, env, tmp_path):
    seed, public = keys
    token, payload = issue_token(seed, days=30, issued_at=NOW)
    gate = make_gate(public, now=NOW)
    assert gate.activate(token).active
    gate_revoked = make_gate(public, now=NOW + 60, revoked={payload["lic"]})
    assert gate_revoked.evaluate().reason == "revoked"


def test_mid_run_expiry_simulated(keys, env):
    """The 30s re-check path: active now, expired at the next evaluate."""
    seed, public = keys
    token, payload = issue_token(seed, days=1, issued_at=NOW)
    gate = make_gate(public, now=NOW)
    assert gate.activate(token).active
    gate_later = make_gate(public, now=NOW + 86_400 + 10)
    assert gate_later.evaluate().reason == "expired"


# ── observation trail ─────────────────────────────────────────────────
def test_heartbeat_chain_and_audit(keys, env, tmp_path):
    seed, public = keys
    token, payload = issue_token(seed, days=30, issued_at=NOW)
    gate = make_gate(public, now=NOW)
    gate.activate(token)
    gate.evaluate(now=NOW + 120)

    store = LicenseStore()
    state = store.read()
    assert store.verify_chain(state["heartbeats"])
    events = [b["event"] for b in state["heartbeats"]]
    assert "activate" in events and "run" in events

    audit_path = tmp_path / "audit.json"
    gate.export_audit(audit_path)
    import json

    bundle = json.loads(audit_path.read_text())
    assert bundle["activation"]["lic"] == payload["lic"]
    assert bundle["device"]["device_id"].startswith("MCDEV-")

    # a deleted heartbeat breaks the chain → detectable tampering
    tampered = json.loads(audit_path.read_text())
    tampered["heartbeats"] = tampered["heartbeats"][1:]
    assert not store.verify_chain(tampered["heartbeats"])


def test_lock_reasons_are_stable_codes(keys, env):
    seed, public = keys
    gate = make_gate(public, now=NOW)
    assert gate.activate("nonsense").reason == "malformed"
    other = crypto.generate_seed()
    assert gate.activate(issue_token(other, days=1)[0]).reason == "bad_signature"


# ── status text: expires_at = 0 means "no expiry", never 1969 ───────────────
# Field report (v1.9.3): the installer screen printed "TESTBUILD-OPEN …
# expires 1969-12-31" because the open build's expires_at=0.0 was formatted
# through time.localtime(0) — epoch zero, the year before 1970. Status lines
# now go through LicenseStatus.valid_until_text, which special-cases 0.

def test_open_build_status_has_no_expiry_text():
    from morphcast.licensing.gate import _open_status

    st = _open_status("MCDEV-TEST-DEVICE")
    assert st.active and st.expires_at == 0.0
    assert st.remaining_text() == ""
    assert st.valid_until_text == "no expiry (open test build)"


def test_valid_until_text_formats_real_expiry():
    from morphcast.licensing.gate import LicenseStatus

    st = LicenseStatus(state="active", expires_at=1_800_000_000)
    expected = time.strftime("%Y-%m-%d %H:%M", time.localtime(1_800_000_000))
    assert st.valid_until_text == expected
