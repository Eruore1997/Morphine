"""Payment providers for the Morphcast license server — Paystack + crypto.

Pure stdlib (hmac / hashlib / json / urllib) on purpose: webhook signature
verification must be unit-testable without a web framework, and each sale
needs only two outbound POSTs — no SDKs.

* **Paystack** — cards, bank transfer, USSD and mobile money (Nigeria,
  Ghana, South Africa, Kenya, ...). Checkout starts with
  `transaction/initialize`; the buyer's browser is redirected to the
returned authorization_url. Completion arrives as a webhook at
  POST /webhooks/paystack, authenticated by an HMAC-SHA512 hex digest of
the RAW request body keyed with the account's SECRET_KEY, sent in the
  `x-paystack-signature` header.

* **NOWPayments** — crypto (BTC, ETH, USDT incl. TRC-20, 200+ coins).
  Checkout starts by creating a hosted invoice; the buyer pays from there.
Completion arrives as an IPN callback at POST /webhooks/crypto,
authenticated by HMAC-SHA512 over the callback's JSON re-encoded with
alphabetically sorted keys and compact separators (equivalent of
JSON.stringify), keyed with the account's IPN secret, sent in the
  `x-nowpayments-sig` header.

Adding another provider (CoinGate, BTCPay, Coinbase Commerce, ...) means
implementing the same five small functions and wiring two routes in app.py.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import urllib.error
import urllib.request

PAYSTACK_API = "https://api.paystack.co"
NOWPAYMENTS_API = "https://api.nowpayments.io/v1"
NOWPAYMENTS_SANDBOX_API = "https://api.sandbox.nowpayments.io/v1"


# ── Paystack ──────────────────────────────────────────────

def paystack_signature(raw_body: bytes, secret_key: str) -> str:
    """HMAC-SHA512 hex digest of the raw webhook body, exactly as received."""
    return hmac.new(secret_key.encode("utf-8"), raw_body, hashlib.sha512).hexdigest()


def paystack_verify(raw_body: bytes, signature: str, secret_key: str) -> bool:
    return hmac.compare_digest(paystack_signature(raw_body, secret_key), signature or "")


def paystack_init_transaction(*, secret_key: str, email: str, amount_subunit: int,
                              currency: str, reference: str, callback_url: str) -> dict:
    """Create a Paystack checkout; returns {'authorization_url', 'reference', ...}."""
    payload = json.dumps({
        "email": email,
        "amount": int(amount_subunit),   # subunits: kobo / cents / pesewas
        "currency": currency,
        "reference": reference,
        "callback_url": callback_url,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{PAYSTACK_API}/transaction/initialize",
        data=payload,
        headers={"Authorization": f"Bearer {secret_key}",
                 "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            answer = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:      # Paystack returns error JSON
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"paystack initialize failed: HTTP {exc.code}: {detail}") from exc
    if not answer.get("status"):
        raise RuntimeError(f"paystack initialize failed: {answer.get('message')}")
    return answer["data"]


def paystack_event(body: dict) -> tuple[str, dict]:
    """Split a verified webhook payload into (event_name, data)."""
    return str(body.get("event", "")), body.get("data") or {}


# ── NOWPayments (crypto) ──────────────────────────────

def nowpayments_signature(payload: dict, ipn_secret: str) -> str:
    """HMAC-SHA512 of the IPN body JSON with sorted keys, compact separators."""
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hmac.new(ipn_secret.encode("utf-8"), body.encode("utf-8"), hashlib.sha512).hexdigest()


def nowpayments_verify(payload: dict, signature: str, ipn_secret: str) -> bool:
    return hmac.compare_digest(nowpayments_signature(payload, ipn_secret), signature or "")


def nowpayments_create_invoice(*, api_key: str, price_amount: float, price_currency: str,
                               order_id: str, order_description: str,
                               ipn_callback_url: str, success_url: str, cancel_url: str,
                               pay_currency: str = "", sandbox: bool = False) -> dict:
    """Create a hosted crypto invoice; returns {'id', 'invoice_url', ...}.

    Leave `pay_currency` empty to let the buyer choose the coin on the
invoice page (recommended: they will typically pick USDT TRC-20).
    """
    payload: dict = {
        "price_amount": float(price_amount),
        "price_currency": price_currency,
        "order_id": order_id,
        "order_description": order_description[:255],
        "ipn_callback_url": ipn_callback_url,
        "success_url": success_url,
        "cancel_url": cancel_url,
    }
    if pay_currency:
        payload["pay_currency"] = pay_currency
    base = NOWPAYMENTS_SANDBOX_API if sandbox else NOWPAYMENTS_API
    req = urllib.request.Request(
        f"{base}/invoice",
        data=json.dumps(payload).encode("utf-8"),
        headers={"x-api-key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            answer = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"nowpayments invoice failed: HTTP {exc.code}: {detail}") from exc
    return answer


def nowpayments_event(body: dict) -> tuple[str, dict]:
    """Split a verified IPN payload into (payment_status, body)."""
    return str(body.get("payment_status", "")).lower(), body
