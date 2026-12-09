"""License-server tests — providers, plans, and the full mint flow.

Everything runs offline: webhook signatures are computed locally, the
Paystack/NOWPayments HTTP calls are stubbed, and minting uses a throwaway
issuer key in a temp directory. The FastAPI route tests skip themselves
when fastapi/httpx are not installed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import sys
from pathlib import Path

import pytest

ISSUER_DIR = Path(__file__).resolve().parents[1] / "issuer"
sys.path.insert(0, str(ISSUER_DIR))

from server import providers  # noqa: E402
from server.plans import PLANS, paystack_amount_subunit  # noqa: E402


# ── Paystack signature (HMAC-SHA512 of the raw body) ──

def test_paystack_signature_roundtrip():
    raw = json.dumps({"event": "charge.success", "data": {"reference": "MCX"}}).encode()
    sig = providers.paystack_signature(raw, "sk_test")
    assert providers.paystack_verify(raw, sig, "sk_test")
    assert not providers.paystack_verify(raw, sig, "sk_other")
    assert not providers.paystack_verify(raw + b"x", sig, "sk_test")
    assert not providers.paystack_verify(raw, "", "sk_test")


# ── NOWPayments signature (sorted-keys compact JSON) ──

def test_nowpayments_signature_sorted_json():
    payload = {"payment_id": 99, "payment_status": "finished", "order_id": "MC1A2B", "b": 2, "a": 1}
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    expected = hmac.new(b"ipn-secret", body.encode(), hashlib.sha512).hexdigest()
    assert providers.nowpayments_verify(payload, expected, "ipn-secret")
    assert not providers.nowpayments_verify(payload, expected, "wrong-secret")
    # key order in the received payload must not matter
    reordered = dict(reversed(list(payload.items())))
    assert providers.nowpayments_verify(reordered, expected, "ipn-secret")


# ── plan catalog sanity ────────────────────

def test_plans_are_sane():
    for plan_id, plan in PLANS.items():
        assert plan["days"] + plan["hours"] > 0, plan_id
        assert plan["price_usd"] > 0 and plan["price_ngn"] > 0, plan_id
        assert plan["tier"] in {"standard", "pro", "studio"}, plan_id
        assert plan["label"], plan_id


def test_paystack_amounts_are_integer_subunits():
    assert paystack_amount_subunit(PLANS["starter"], "NGN") == 750_000
    assert paystack_amount_subunit(PLANS["starter"], "USD") == 500
    assert paystack_amount_subunit(PLANS["pro"], "NGN") == 1_800_000
    assert paystack_amount_subunit(PLANS["studio"], "USD") == 4_000


# ── full flow through the app (needs fastapi + httpx) ──

class TestServerFlow:
    @pytest.fixture()
    def client(self, monkeypatch, tmp_path):
        pytest.importorskip("fastapi")
        pytest.importorskip("httpx")
        from morphcast.licensing import crypto

        seed = crypto.generate_seed()
        key_file = tmp_path / "private-key.json"
        key_file.write_text(json.dumps({
            "kty": "MC-ED25519",
            "seed_b64": base64.urlsafe_b64encode(seed).decode(),
            "created": "test", "backend": "test", "warning": "",
        }))
        monkeypatch.setenv("ISSUER_PRIVATE_KEY", str(key_file))
        monkeypatch.setenv("MC_DATA_DIR", str(tmp_path / "data"))
        monkeypatch.setenv("MC_LEDGER_PATH", str(tmp_path / "ledger.json"))
        monkeypatch.setenv("MC_REVOKED_PATH", str(tmp_path / "revoked.json"))
        monkeypatch.setenv("BASE_URL", "https://lic.example")
        monkeypatch.setenv("PAYSTACK_SECRET_KEY", "sk_test")
        monkeypatch.setenv("NOWPAYMENTS_IPN_SECRET", "ipn-secret")
        monkeypatch.setenv("NOWPAYMENTS_API_KEY", "np-key")

        import importlib
        import server.app as server_app

        importlib.reload(server_app)          # re-read env into CFG
        from fastapi.testclient import TestClient

        return TestClient(server_app.app), tmp_path, server_app

    def test_healthz_reports_providers(self, client):
        c, _, _ = client
        data = c.get("/healthz").json()
        assert data["ok"] and data["paystack"] and data["crypto"] and data["issuer_key"]

    def test_unknown_plan_404(self, client):
        c, _, _ = client
        assert c.post("/checkout/paystack/nope", data={"email": "x@y.z"}).status_code == 404

    def test_paystack_webhook_rejects_bad_signature(self, client):
        c, _, _ = client
        r = c.post("/webhooks/paystack", content=b"{}", headers={"x-paystack-signature": "00"})
        assert r.status_code == 400

    def test_crypto_webhook_rejects_bad_signature(self, client):
        c, _, _ = client
        r = c.post("/webhooks/crypto", json={"payment_status": "finished"},
                   headers={"x-nowpayments-sig": "00"})
        assert r.status_code == 400

    def test_checkout_webhook_pickup(self, client, monkeypatch):
        c, tmp, server_app = client
        # stub the outbound Paystack API call: return our reference untouched
        monkeypatch.setattr(
            server_app.providers, "paystack_init_transaction",
            lambda **kw: {"authorization_url": "https://checkout.paystack.com/x",
                          "reference": kw["reference"]})
        r = c.post("/checkout/paystack/starter", data={"email": "buyer@example.com"},
                   follow_redirects=False)
        assert r.status_code == 303
        assert r.headers["location"].startswith("https://checkout.paystack.com/")

        orders = json.loads((tmp / "data" / "orders.json").read_text())["orders"]
        rec = next(iter(orders.values()))
        assert rec["status"] == "pending"
        assert rec["reference"] == rec["order_id"]

        body = json.dumps({"event": "charge.success",
                           "data": {"status": "success", "reference": rec["reference"],
                                    "amount": rec["amount_subunit"]}}).encode()
        sig = hmac.new(b"sk_test", body, hashlib.sha512).hexdigest()
        r = c.post("/webhooks/paystack", content=body, headers={"x-paystack-signature": sig})
        assert r.status_code == 200 and r.json()["licensed"] == rec["order_id"]

        # key pickup page shows an MC1 key; ledger has exactly one entry
        page = c.get(f"/key/{rec['order_id']}")
        assert page.status_code == 200 and "MC1." in page.text
        ledger = json.loads((tmp / "ledger.json").read_text())["licenses"]
        assert len(ledger) == 1 and ledger[0]["email"] == "buyer@example.com"

        # replaying the webhook must NOT mint twice
        c.post("/webhooks/paystack", content=body, headers={"x-paystack-signature": sig})
        ledger = json.loads((tmp / "ledger.json").read_text())["licenses"]
        assert len(ledger) == 1

    def test_underpayment_rejected(self, client, monkeypatch):
        c, tmp, server_app = client
        monkeypatch.setattr(
            server_app.providers, "paystack_init_transaction",
            lambda **kw: {"authorization_url": "https://checkout.paystack.com/x",
                          "reference": kw["reference"]})
        c.post("/checkout/paystack/starter", data={"email": "cheap@example.com"},
               follow_redirects=False)
        rec = next(iter(json.loads((tmp / "data" / "orders.json").read_text())["orders"].values()))
        body = json.dumps({"event": "charge.success",
                           "data": {"status": "success", "reference": rec["reference"],
                                    "amount": 100}}).encode()  # way below price
        sig = hmac.new(b"sk_test", body, hashlib.sha512).hexdigest()
        r = c.post("/webhooks/paystack", content=body, headers={"x-paystack-signature": sig})
        assert r.status_code == 402

    def test_crypto_flow_mints_on_finished(self, client, monkeypatch):
        c, tmp, server_app = client
        monkeypatch.setattr(
            server_app.providers, "nowpayments_create_invoice",
            lambda **kw: {"id": "inv-1", "invoice_url": "https://nowpayments.io/payment?iid=1"})
        r = c.post("/checkout/crypto/pro", data={"email": "crypto@example.com"},
                   follow_redirects=False)
        assert r.status_code == 303 and "nowpayments.io" in r.headers["location"]
        rec = next(iter(json.loads((tmp / "data" / "orders.json").read_text())["orders"].values()))

        # 'confirming' arrives first — must NOT mint
        early = {"payment_id": 7, "payment_status": "confirming", "order_id": rec["order_id"]}
        sig = providers.nowpayments_signature(early, "ipn-secret")
        r = c.post("/webhooks/crypto", json=early, headers={"x-nowpayments-sig": sig})
        assert r.status_code == 200 and "ignored" in r.json()
        ledger_file = tmp / "ledger.json"
        early_entries = json.loads(ledger_file.read_text())["licenses"] if ledger_file.exists() else []
        assert len(early_entries) == 0

        # 'finished' mints
        early["payment_status"] = "finished"
        sig = providers.nowpayments_signature(early, "ipn-secret")
        r = c.post("/webhooks/crypto", json=early, headers={"x-nowpayments-sig": sig})
        assert r.json()["licensed"] == rec["order_id"]
        ledger = json.loads((tmp / "ledger.json").read_text())["licenses"]
        assert len(ledger) == 1 and ledger[0]["plan"] == "pro"

    def test_heartbeat_records_and_returns_revocations(self, client, monkeypatch):
        c, tmp, server_app = client
        # seed a ledger entry by minting first
        monkeypatch.setattr(
            server_app.providers, "paystack_init_transaction",
            lambda **kw: {"authorization_url": "https://x", "reference": kw["reference"]})
        c.post("/checkout/paystack/starter", data={"email": "hb@example.com"},
               follow_redirects=False)
        rec = next(iter(json.loads((tmp / "data" / "orders.json").read_text())["orders"].values()))
        body = json.dumps({"event": "charge.success",
                           "data": {"status": "success", "reference": rec["reference"],
                                    "amount": rec["amount_subunit"]}}).encode()
        sig = hmac.new(b"sk_test", body, hashlib.sha512).hexdigest()
        c.post("/webhooks/paystack", content=body, headers={"x-paystack-signature": sig})
        lic = json.loads((tmp / "ledger.json").read_text())["licenses"][0]["lic"]

        bundle = {"activation": {"lic": lic},
                  "device": {"device_id": "MCDEV-1111-2222-3333"},
                  "heartbeats": [{"ts": 1}, {"ts": 2}],
                  "chain_ok": True, "exported_at": 3}
        r = c.post("/heartbeats", json=bundle)
        data = r.json()
        assert data["ok"] and data["license_known"] and data["revoked"] == []
        hb_files = list((tmp / "data" / "heartbeats").glob("*.jsonl"))
        assert len(hb_files) == 1
        # ledger entry now carries the device in its seen map
        entry = json.loads((tmp / "ledger.json").read_text())["licenses"][0]
        assert "MCDEV-1111-2222-3333" in entry["seen"]
        # revocation feed works standalone
        assert "revoked" in c.get("/revocations").json()

    def test_key_page_404_for_unknown_order(self, client):
        c, _, _ = client
        assert c.get("/key/MCDOESNOTEXIST1").status_code == 404
