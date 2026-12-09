# Morphcast license server — self-serve checkout (Paystack + crypto)

A tiny FastAPI service that sells Morphcast license keys while you sleep.
Buyers pick a plan on the landing page, pay with **Paystack** (cards, bank
transfer, USSD, mobile money) or **crypto** (NOWPayments: BTC, ETH, USDT —
TRC-20 included, 200+ coins), and the server mints a real MC1 license key
the moment the provider's **signed webhook** confirms the money. The key
shows up on a pickup page (`/key/<order-id>`) and is optionally emailed.
The desktop app does not change at all — buyers still activate with
`python -m morphcast --activate <KEY>`.

```
landing (/)  →  checkout (Paystack / NOWPayments hosted page)
             →  provider confirms payment
             →  signed webhook  →  signature verified
             →  MC1 key minted with YOUR issuer key
             →  /key/<order-id> pickup page  +  optional email
```

The server holds the SAME issuer keypair as `licensectl.py`
(`issuer/private-key.json`), so every key it mints validates against the
public key already baked into the app. Issued keys land in the same
`issuer/ledger.json` — `python licensectl.py inspect` shows them next to
hand-issued ones, and `licensectl revoke <id>` kills them the same way.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI app: landing, checkout, webhooks, key pickup, heartbeats |
| `providers.py` | Paystack + NOWPayments clients, webhook signature verification (pure stdlib) |
| `plans.py` | **The plan catalog — edit prices/durations here** |
| `requirements.txt` | fastapi + uvicorn |
| `../../tests/test_payment_server.py` | Offline tests: signatures, plans, full checkout→webhook→key flow |

## Setup

### 1. Issuer key

The server must sign with the same key the app trusts:

```bash
cd issuer
python licensectl.py keygen        # first time only — creates private-key.json
```

On hosts without a filesystem (some PaaS free tiers), set
`ISSUER_SEED_B64` instead — the base64 seed from `private-key.json`.

### 2. Paystack (cards / bank transfer / USSD / mobile money)

1. Create a Paystack business account (Nigeria, Ghana, South Africa, Kenya).
2. Dashboard → **Settings → API Keys & Webhooks**: copy the **Secret Key**
   (`sk_test_...` for tests, `sk_live_...` for real money).
3. Set the webhook URL to `https://your-domain/webhooks/paystack`
   (both on the test and the live profile).
4. Test mode: pay with the documented test card
   `4084 0840 8408 4081` (any future expiry, CVV `408`, OTP `123456`).
5. Go live by swapping in the live secret key — the webhook URL stays.

Default settlement currency is NGN (`PAYSTACK_CURRENCY`); prices per
currency live in `plans.py`.

### 3. Crypto via NOWPayments

1. Create a NOWPayments account, complete payouts onboarding
   (settles to your wallet or fiat).
2. Dashboard → **API keys**: create an API key.
3. Account settings → set an **IPN secret**; put the same string in
   `NOWPAYMENTS_IPN_SECRET`. Invoices are created with the callback
   `https://your-domain/webhooks/crypto` automatically.
4. Buyers choose the coin on the hosted invoice page (USDT-TRC-20 is the
   usual pick in West Africa). Minting fires on `payment_status=finished`;
   set `NOWPAYMENTS_MINT_ON=confirmed` if you accept the (slightly less
   final) earlier state.
5. `NOWPAYMENTS_SANDBOX=1` points the integration at their sandbox API for
   dry runs.

### 4. Run

```bash
cd issuer
pip install -r server/requirements.txt
export BASE_URL="https://your-domain"          # required for checkout; no trailing slash
export PAYSTACK_SECRET_KEY="sk_live_..."       # optional — hides Paystack buttons if unset
export NOWPAYMENTS_API_KEY="..."
export NOWPAYMENTS_IPN_SECRET="..."
uvicorn server.app:app --host 0.0.0.0 --port 8000     # single worker by design
```

Check `https://your-domain/healthz` — it shows which providers are live.

## Environment variables

| Variable | Required | Meaning |
| --- | --- | --- |
| `BASE_URL` | for checkout | Public https URL of this server, no trailing slash |
| `ISSUER_PRIVATE_KEY` | no | Path to `private-key.json` (default `issuer/private-key.json`) |
| `ISSUER_SEED_B64` | no | Alternative to the key file (PaaS without disk) |
| `MC_LEDGER_PATH` | no | ledger.json path (default `issuer/ledger.json`) |
| `MC_REVOKED_PATH` | no | Issuer-side revoked.json (default `issuer/revoked.json`) |
| `MC_DATA_DIR` | no | Orders + heartbeat store (default `issuer/server-data`, gitignored) |
| `PAYSTACK_SECRET_KEY` | for Paystack | `sk_...` — never the public key |
| `PAYSTACK_CURRENCY` | no | `NGN` (default), `USD`, `GHS`, `ZAR`, `KES` |
| `NOWPAYMENTS_API_KEY` | for crypto | NOWPayments API key |
| `NOWPAYMENTS_IPN_SECRET` | for crypto | Must match the IPN secret in their dashboard |
| `NOWPAYMENTS_MINT_ON` | no | `finished` (default) or `confirmed` |
| `NOWPAYMENTS_SANDBOX` | no | `1` → sandbox API |
| `SMTP_HOST` / `SMTP_PORT` / `SMTP_USER` / `SMTP_PASSWORD` / `MAIL_FROM` | no | Email delivery of keys (SSL; port 465 default) |

## Deploy notes

- **HTTPS is mandatory** — webhooks and license keys travel over it.
  Render/Railway/fly.io terminate TLS for you; on a VPS put Caddy or
  nginx+certbot in front.
- **Render**: New Web Service → repo → Root Directory `issuer` → Build
  `pip install -r server/requirements.txt` → Start
  `uvicorn server.app:app --host 0.0.0.0 --port $PORT` → add the env vars.
  Free tiers sleep between requests; webhooks wake the service, but for
  reliable pickup use the cheap always-on tier or a small VPS.
- **Disk**: `server-data/` (orders, heartbeats) and `private-key.json`
  should live on a persistent volume. Back the private key up — it *is*
  your revenue. If the host is diskless, use `ISSUER_SEED_B64` and keep
  orders in `MC_DATA_DIR` on a mounted disk or accept order loss (the
  ledger of issued keys should still persist — point `MC_LEDGER_PATH` at
  durable storage).
- **One worker**: uvicorn's default single worker is intentional; order
  state is file-backed with a process lock.

## Security model

- Keys are minted **only** inside verified provider webhooks — never on the
  browser redirect, which can be spoofed.
- Paystack webhook: HMAC-SHA512 over the raw body with your secret key
  (`x-paystack-signature`). Underpayments are rejected (amount checked
  against the plan).
- NOWPayments IPN: HMAC-SHA512 over the JSON re-encoded with sorted keys
  (`x-nowpayments-sig`).
- The pickup link `/key/<order-id>` is a bearer capability: 10 random bytes,
  unguessable, same link the email contains. Anyone with it can read that
  one key — treat it like the receipt.
- All secrets are env vars; `server-data/` and every issuer secret are
  gitignored. When public, put a rate limiter (Cloudflare, Caddy) in front.

## Testing offline

```bash
cd ..   # repo root
pip install httpx
pytest tests/test_payment_server.py
```

covers both signature schemes, plan sanity, and a full
checkout → webhook → key-pickup flow with a test issuer key — no network,
no provider accounts needed.

## Heartbeats & live revocation (the hook for phase 2)

`POST /heartbeats` accepts the same JSON bundle
`python -m morphcast --export-audit audit.json` produces, files it under
`server-data/heartbeats/`, merges per-device usage into the ledger, and
answers with `{revoked, server_time}` — plus `GET /revocations`. A future
app build that posts its heartbeat here can lock revoked keys within
minutes and give you live concurrent-use detection (README roadmap #7's
"heartbeat endpoint upgrade" starts here).
