"""Morphcast license server — self-serve checkout, webhook-verified key
minting (Paystack + crypto), heartbeat intake.

Owner-side infrastructure. It runs wherever you deploy it (Render, Railway,
a small VPS) and needs the SAME issuer keypair as issuer/licensectl.py —
keys it mints validate against the public half already baked into every
shipped app.

Quick start (from the issuer/ directory):
    pip install -r server/requirements.txt
    python licensectl.py keygen                  # once — or copy your existing private-key.json
    export BASE_URL="https://your-domain"
    export PAYSTACK_SECRET_KEY="sk_..."          # cards / bank / USSD / mobile money
    export NOWPAYMENTS_API_KEY="..."             # crypto (BTC, ETH, USDT-TRC20, ...)
    export NOWPAYMENTS_IPN_SECRET="..."
    uvicorn server.app:app --host 0.0.0.0 --port 8000

Then point the providers at it:
    Paystack dashboard → Settings → Webhooks → https://your-domain/webhooks/paystack
    NOWPayments invoices set their IPN callback automatically (ipn_callback_url).

Buyers pick a plan on the landing page, pay, and the server mints a key on
the provider's SIGNED webhook — never on the browser redirect. Keys are
shown on /key/<order-id> and (optionally) emailed.

Secrets live in environment variables only. server-data/ (orders,
heartbeats) is gitignored via issuer/.gitignore. Run a single uvicorn
worker: order state is file-backed and guarded by a process lock.
"""

from __future__ import annotations

import base64
import html
import json
import os
import secrets
import smtplib
import sys
import threading
import time
from email.message import EmailMessage
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

ISSUER_DIR = Path(__file__).resolve().parents[1]
PKG_ROOT = ISSUER_DIR.parent
for _p in (str(PKG_ROOT), str(ISSUER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from morphcast.licensing import crypto, issue_token, new_license_id  # noqa: E402
from server import providers                                          # noqa: E402
from server.plans import PLANS, paystack_amount_subunit, plan_or_none  # noqa: E402

app = FastAPI(title="Morphcast license server", docs_url=None, redoc_url=None)


class Cfg:
    """All configuration comes from environment variables — nothing secret in code."""

    def __init__(self) -> None:
        self.private_key_path = Path(os.environ.get("ISSUER_PRIVATE_KEY", str(ISSUER_DIR / "private-key.json")))
        self.ledger_path = Path(os.environ.get("MC_LEDGER_PATH", str(ISSUER_DIR / "ledger.json")))
        self.revoked_path = Path(os.environ.get("MC_REVOKED_PATH", str(ISSUER_DIR / "revoked.json")))
        self.data_dir = Path(os.environ.get("MC_DATA_DIR", str(ISSUER_DIR / "server-data")))
        self.base_url = os.environ.get("BASE_URL", "").rstrip("/")
        self.paystack_secret = os.environ.get("PAYSTACK_SECRET_KEY", "")
        self.paystack_currency = os.environ.get("PAYSTACK_CURRENCY", "NGN").upper()
        self.nowpayments_key = os.environ.get("NOWPAYMENTS_API_KEY", "")
        self.nowpayments_ipn_secret = os.environ.get("NOWPAYMENTS_IPN_SECRET", "")
        self.nowpayments_mint_on = os.environ.get("NOWPAYMENTS_MINT_ON", "finished").lower()
        self.nowpayments_sandbox = os.environ.get("NOWPAYMENTS_SANDBOX", "").lower() in ("1", "true", "yes")
        self.smtp_host = os.environ.get("SMTP_HOST", "")
        self.smtp_port = int(os.environ.get("SMTP_PORT", "465"))
        self.smtp_user = os.environ.get("SMTP_USER", "")
        self.smtp_password = os.environ.get("SMTP_PASSWORD", "")
        self.mail_from = os.environ.get("MAIL_FROM", self.smtp_user)


CFG = Cfg()
_ORDERS_LOCK = threading.Lock()
_ORDERS_FILE = CFG.data_dir / "orders.json"


# ── issuer key + persistence ─────────────────────────────

def _read_seed() -> bytes:
    """The Ed25519 seed — env override first (PaaS deploys), then the key file."""
    b64 = os.environ.get("ISSUER_SEED_B64", "").strip()
    if not b64:
        try:
            b64 = json.loads(CFG.private_key_path.read_text())["seed_b64"]
        except (OSError, ValueError, KeyError):
            raise HTTPException(status_code=503,
                                detail="issuer key unavailable — set ISSUER_PRIVATE_KEY or ISSUER_SEED_B64")
    try:
        seed = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4))
        if len(seed) != 32:
            raise ValueError(f"seed must be 32 bytes, got {len(seed)}")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"issuer key corrupt: {exc}") from exc
    return seed


def _load_orders() -> dict:
    try:
        return json.loads(_ORDERS_FILE.read_text())
    except (OSError, ValueError):
        return {"orders": {}}


def _save_orders(orders: dict) -> None:
    CFG.data_dir.mkdir(parents=True, exist_ok=True)
    _ORDERS_FILE.write_text(json.dumps(orders, indent=2))


def _save_order(rec: dict) -> None:
    with _ORDERS_LOCK:
        orders = _load_orders()
        orders.setdefault("orders", {})[rec["order_id"]] = rec
        _save_orders(orders)


def _find_order(*, reference: str = "", order_id: str = "") -> dict | None:
    orders = _load_orders().get("orders", {})
    if order_id:
        return orders.get(order_id)
    for rec in orders.values():
        if rec.get("reference") == reference or rec.get("order_id") == reference:
            return rec
    return None


def _append_ledger(entry: dict) -> None:
    """Same ledger.json format as licensectl — `licensectl inspect` shows these."""
    try:
        ledger = json.loads(CFG.ledger_path.read_text())
    except (OSError, ValueError):
        ledger = {"licenses": []}
    ledger.setdefault("licenses", []).append(entry)
    CFG.ledger_path.parent.mkdir(parents=True, exist_ok=True)
    CFG.ledger_path.write_text(json.dumps(ledger, indent=2))


def _revoked_ids() -> list[str]:
    ids: set[str] = set()
    path = CFG.revoked_path if CFG.revoked_path.exists() else (PKG_ROOT / "morphcast" / "licensing" / "revoked.json")
    try:
        data = json.loads(path.read_text())
        ids |= {str(e.get("lic")) for e in data.get("licenses", []) if e.get("lic")}
    except (OSError, ValueError):
        pass
    try:
        ledger = json.loads(CFG.ledger_path.read_text())
        ids |= {e["lic"] for e in ledger.get("licenses", []) if e.get("status") == "revoked"}
    except (OSError, ValueError):
        pass
    return sorted(ids)


def _mint_and_record(rec: dict, plan: dict) -> None:
    """Mint the MC1 key for a paid order. Caller must hold _ORDERS_LOCK."""
    seed = _read_seed()
    token, payload = issue_token(
        seed,
        days=plan["days"], hours=plan["hours"],
        note=f"{rec['plan']} · {rec['email']}",
        tier=plan["tier"], device="", features=["all"],
    )
    rec.update({"status": "paid", "paid_at": int(time.time()), "token": token,
                "license_id": payload["lic"]})
    orders = _load_orders()
    orders.setdefault("orders", {})[rec["order_id"]] = rec
    _save_orders(orders)
    _append_ledger({
        "lic": payload["lic"], "sub": payload["sub"], "tier": payload["tier"],
        "iat": payload["iat"], "exp": payload["exp"], "dev": "",
        "feat": payload["feat"], "status": "issued",
        "created": time.strftime("%Y-%m-%d %H:%M"), "seen": {},
        "order_id": rec["order_id"], "provider": rec["provider"],
        "email": rec["email"], "plan": rec["plan"],
    })
    print(f"[license-server] minted {payload['lic']} for {rec['email']} "
          f"({rec['plan']} via {rec['provider']})")
    _email_key(rec)


def _email_key(rec: dict) -> None:
    if not (CFG.smtp_host and CFG.mail_from and rec.get("token")):
        return
    try:
        msg = EmailMessage()
        msg["Subject"] = f"Your Morphcast license key — {rec['plan']}"
        msg["From"] = CFG.mail_from
        msg["To"] = rec["email"]
        msg.set_content(
            "Thanks for buying Morphcast!\n\n"
            f"Your license key ({rec['plan']}):\n\n{rec['token']}\n\n"
            "Activate it:\n"
            f'  python -m morphcast --activate "{rec["token"]}"\n\n'
            "or paste it into the LICENSE panel in the app.\n"
            f"Pick it up again any time: {CFG.base_url}/key/{rec['order_id']}\n")
        with smtplib.SMTP_SSL(CFG.smtp_host, CFG.smtp_port, timeout=30) as smtp:
            if CFG.smtp_user:
                smtp.login(CFG.smtp_user, CFG.smtp_password)
            smtp.send_message(msg)
        print(f"[license-server] key emailed to {rec['email']}")
    except Exception as exc:  # noqa: BLE001 — email is best-effort, pickup page always works
        print(f"[license-server] email failed for order {rec['order_id']}: {exc}")


# ── pages ────────────────────────────────────────────

_CSS = (":root{color-scheme:dark}body{font-family:system-ui,sans-serif;background:#0d1117;"
        "color:#e6edf3;margin:0}main{max-width:880px;margin:0 auto;padding:40px 20px 80px}"
        "h1{font-size:1.6rem}.sub{color:#8b949e}.plans{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin-top:28px}"
        ".card{border:1px solid #30363d;border-radius:10px;padding:20px;background:#161b22}"
        ".card h2{margin:0 0 4px;font-size:1.05rem}.price{font-size:1.5rem;margin:10px 0 2px}"
        ".ngn{color:#8b949e;font-size:.9rem}form{display:flex;flex-direction:column;gap:8px;"
        "margin-top:14px}input{background:#0d1117;border:1px solid #30363d;color:#e6edf3;"
        "border-radius:6px;padding:9px 10px}button{border:0;border-radius:6px;padding:10px;"
        "font-weight:600;cursor:pointer}.pay{background:#2da44e;color:#fff}.crypto{background:#1f6feb;"
        "color:#fff}button:disabled{opacity:.45;cursor:not-allowed}code{background:#161b22;"
        "border:1px solid #30363d;padding:2px 6px;border-radius:5px;word-break:break-all}"
        ".note{color:#8b949e;font-size:.85rem}a{color:#58a6ff}")


def _shell(title: str, body: str, refresh: int = 0) -> str:
    meta = f'<meta http-equiv="refresh" content="{refresh}">' if refresh else ""
    return (f'<!doctype html><html><head><meta charset="utf-8">{meta}'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>{_CSS}</style></head>'
            f'<body><main>{body}</main></body></html>')


def _plan_card(plan_id: str, plan: dict) -> str:
    ps_ok = bool(CFG.paystack_secret)
    np_ok = bool(CFG.nowpayments_key and CFG.nowpayments_ipn_secret)
    currency = CFG.paystack_currency
    if currency == "NGN":
        fiat = f"₦{plan['price_ngn']:,.0f}"
        alt = f"≈ ${plan['price_usd']:,.2f} in crypto"
    else:
        fiat = f"{plan['price_usd']:,.2f} {currency}"
        alt = f"≈ ${plan['price_usd']:,.2f} in crypto"
    return f"""<div class="card"><h2>{html.escape(plan['label'])}</h2>
<div class="price">{fiat}</div><div class="ngn">{alt}</div>
<form method="post" action="/checkout/paystack/{plan_id}">
<input type="email" name="email" placeholder="you@example.com" required>
<button class="pay" {'disabled' if not ps_ok else ''}>Pay with card / bank / USSD{'' if ps_ok else ' (not configured)'}</button></form>
<form method="post" action="/checkout/crypto/{plan_id}">
<input type="email" name="email" placeholder="you@example.com" required>
<button class="crypto" {'disabled' if not np_ok else ''}>Pay with crypto{'' if np_ok else ' (not configured)'}</button></form></div>"""


@app.get("/", response_class=HTMLResponse)
def landing() -> str:
    cards = "".join(_plan_card(pid, p) for pid, p in PLANS.items())
    body = (f"<h1>Morphcast</h1>"
            f'<p class="sub">Real-time AI persona transformation — webcam in, transformed camera out. '
            f"Pick a plan, pay, and your license key appears instantly (and is emailed when mail is configured).</p>"
            f'<div class="plans">{cards}</div>'
            f'<p class="note">Keys are issued automatically once the payment provider\'s signed webhook confirms '
            f"your payment — usually seconds after checkout. This page never sees card or wallet data.</p>")
    return _shell("Morphcast — get a license", body)


@app.get("/plans")
def plans_json() -> JSONResponse:
    return JSONResponse(dict(PLANS))


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True,
            "paystack": bool(CFG.paystack_secret),
            "crypto": bool(CFG.nowpayments_key and CFG.nowpayments_ipn_secret),
            "issuer_key": CFG.private_key_path.exists() or bool(os.environ.get("ISSUER_SEED_B64")),
            "base_url": bool(CFG.base_url)}


# ── checkout ────────────────────────────────────────

def _new_order_id() -> str:
    return "MC" + secrets.token_hex(5).upper()      # 80-bit random — the /key/ link is the receipt


@app.post("/checkout/paystack/{plan_id}")
def checkout_paystack(plan_id: str, email: str = Form(...)):
    plan = plan_or_none(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail="unknown plan")
    if not (CFG.paystack_secret and CFG.base_url):
        raise HTTPException(status_code=503, detail="Paystack is not configured on this server")
    order_id = _new_order_id()
    data = providers.paystack_init_transaction(
        secret_key=CFG.paystack_secret,
        email=email,
        amount_subunit=paystack_amount_subunit(plan, CFG.paystack_currency),
        currency=CFG.paystack_currency,
        reference=order_id,
        callback_url=f"{CFG.base_url}/key/{order_id}",
    )
    _save_order({"order_id": order_id, "plan": plan_id, "email": email,
                 "provider": "paystack", "reference": order_id,
                 "amount_subunit": paystack_amount_subunit(plan, CFG.paystack_currency),
                 "currency": CFG.paystack_currency,
                 "status": "pending", "created": int(time.time())})
    return RedirectResponse(data["authorization_url"], status_code=303)


@app.post("/checkout/crypto/{plan_id}")
def checkout_crypto(plan_id: str, email: str = Form(...)):
    plan = plan_or_none(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail="unknown plan")
    if not (CFG.nowpayments_key and CFG.nowpayments_ipn_secret and CFG.base_url):
        raise HTTPException(status_code=503, detail="crypto payments are not configured on this server")
    order_id = _new_order_id()
    inv = providers.nowpayments_create_invoice(
        api_key=CFG.nowpayments_key,
        price_amount=plan["price_usd"], price_currency="USD",
        order_id=order_id, order_description=f"Morphcast {plan_id} license ({email})",
        ipn_callback_url=f"{CFG.base_url}/webhooks/crypto",
        success_url=f"{CFG.base_url}/key/{order_id}",
        cancel_url=CFG.base_url + "/",
        sandbox=CFG.nowpayments_sandbox,
    )
    url = inv.get("invoice_url") or (inv.get("data") or {}).get("invoice_url")
    if not url:
        raise HTTPException(status_code=502, detail=f"invoice creation failed: {inv}")
    _save_order({"order_id": order_id, "plan": plan_id, "email": email,
                 "provider": "crypto", "invoice_id": str(inv.get("id", "")),
                 "price_usd": plan["price_usd"],
                 "status": "pending", "created": int(time.time())})
    return RedirectResponse(url, status_code=303)


# ── webhooks (the only path that mints keys) ────────

@app.post("/webhooks/paystack")
async def webhook_paystack(request: Request):
    if not CFG.paystack_secret:
        raise HTTPException(status_code=503, detail="paystack not configured")
    raw = await request.body()
    if not providers.paystack_verify(raw, request.headers.get("x-paystack-signature", ""), CFG.paystack_secret):
        raise HTTPException(status_code=400, detail="bad signature")
    event, data = providers.paystack_event(json.loads(raw or b"{}"))
    if event != "charge.success" or data.get("status") != "success":
        return {"received": True, "ignored": event or "no charge.success"}
    rec = _find_order(reference=str(data.get("reference", "")))
    if rec is None:
        return {"received": True, "ignored": "unknown reference"}
    expected = rec.get("amount_subunit")
    if expected is not None and int(data.get("amount", -1)) < int(expected):
        print(f"[license-server] UNDERPAY on order {rec['order_id']}: "
              f"{data.get('amount')} < {expected} — NOT minting")
        raise HTTPException(status_code=402, detail="amount below plan price")
    with _ORDERS_LOCK:
        fresh = _load_orders().get("orders", {}).get(rec["order_id"])
        if fresh and fresh.get("status") != "paid":
            _mint_and_record(fresh, plan_or_none(fresh["plan"]))
    return {"received": True, "licensed": rec["order_id"]}


@app.post("/webhooks/crypto")
async def webhook_crypto(request: Request):
    if not (CFG.nowpayments_key and CFG.nowpayments_ipn_secret):
        raise HTTPException(status_code=503, detail="crypto not configured")
    try:
        body = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="body must be JSON") from exc
    if not providers.nowpayments_verify(body, request.headers.get("x-nowpayments-sig", ""),
                                        CFG.nowpayments_ipn_secret):
        raise HTTPException(status_code=400, detail="bad signature")
    status, _ = providers.nowpayments_event(body)
    if status != CFG.nowpayments_mint_on:
        return {"received": True, "ignored": status or "unknown status"}
    rec = _find_order(order_id=str(body.get("order_id", "")))
    if rec is None:
        return {"received": True, "ignored": "unknown order_id"}
    payment_id = str(body.get("payment_id", ""))
    with _ORDERS_LOCK:
        fresh = _load_orders().get("orders", {}).get(rec["order_id"])
        if fresh is None:
            return {"received": True, "ignored": "order vanished"}
        if fresh.get("status") == "paid":
            return {"received": True, "licensed": fresh["order_id"], "duplicate": True}
        fresh["payment_id"] = payment_id
        _mint_and_record(fresh, plan_or_none(fresh["plan"]))
    return {"received": True, "licensed": rec["order_id"]}


# ── key pickup ──────────────────────────────────────

@app.get("/key/{order_id}", response_class=HTMLResponse)
def key_page(order_id: str):
    rec = _load_orders().get("orders", {}).get(order_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="unknown order")
    if rec.get("status") != "paid":
        body = (f"<h1>Payment received — finalizing…</h1>"
                f"<p>Order <code>{html.escape(order_id)}</code> is confirmed, but the provider's signed "
                f"webhook has not completed yet. This usually takes seconds."
                f"</p><p><a href=\"/key/{html.escape(order_id)}\">Refresh</a> in a moment — this page updates itself.</p>")
        return _shell("Morphcast — finalizing", body, refresh=4)
    token = html.escape(rec["token"])
    body = (f"<h1>Your Morphcast license key</h1>"
            f"<p class=\"sub\">{html.escape(rec.get('plan', ''))} · bound to the first device that activates it · "
            f"keep this page or the email for later re-activation.</p>"
            f"<p><code>{token}</code></p>"
            f"<p>Activate now:</p>"
            f"<p><code>python -m morphcast --activate \"{token}\"</code></p>"
            f"<p class=\"note\">Or paste the key into the LICENSE panel of the app "
            f"(the panel also shows the device id, for hard-bound keys).</p>")
    return _shell("Morphcast — your license", body)


# ── heartbeat intake + live revocation ─────────────

@app.post("/heartbeats")
async def heartbeats(request: Request):
    """Accept an audit bundle from `python -m morphcast --export-audit`.

    Response carries the current revocation list + server time, so a future
app build can poll/POST here and lock revoked keys within minutes.
    """
    try:
        bundle = await request.json()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="body must be the JSON audit bundle") from exc
    if not isinstance(bundle, dict):
        raise HTTPException(status_code=400, detail="bundle must be a JSON object")
    activation = bundle.get("activation") or {}
    lic = str(activation.get("lic", ""))
    device = str((bundle.get("device") or {}).get("device_id", "?"))
    heartbeats_list = bundle.get("heartbeats") or []
    _record_heartbeat(lic, device, len(heartbeats_list), bundle)
    known = any(e.get("lic") == lic for e in _ledger_entries())
    return {"ok": True, "server_time": int(time.time()), "revoked": _revoked_ids(),
            "license_known": known, "chain_ok": bundle.get("chain_ok")}


@app.get("/revocations")
def revocations():
    return {"revoked": _revoked_ids(), "server_time": int(time.time())}


def _ledger_entries() -> list[dict]:
    try:
        return json.loads(CFG.ledger_path.read_text()).get("licenses", [])
    except (OSError, ValueError):
        return []


def _record_heartbeat(lic: str, device: str, count: int, bundle: dict) -> None:
    CFG.data_dir.mkdir(parents=True, exist_ok=True)
    hb_dir = CFG.data_dir / "heartbeats"
    hb_dir.mkdir(exist_ok=True)
    line = json.dumps({"received_at": int(time.time()), "license": lic, "device": device,
                       "count": count, "chain_ok": bundle.get("chain_ok"),
                       "bundle": bundle}, ensure_ascii=False)
    with (hb_dir / (time.strftime("%Y-%m") + ".jsonl")).open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    if not lic:
        return
    entries = _ledger_entries()
    for entry in entries:
        if entry.get("lic") == lic:
            seen = entry.setdefault("seen", {})
            info = seen.setdefault(device, {"count": 0, "first_seen": int(time.time())})
            info["count"] = int(info.get("count", 0)) + count
            info["last_seen"] = int(time.time())
            CFG.ledger_path.write_text(json.dumps({"licenses": entries}, indent=2))
            break
