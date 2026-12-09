"""Checkout plans for the Morphcast license server.

EDIT PRICES / DURATIONS TO TASTE — this is the only file you touch to
re-price the product. Each plan mints exactly one license key of the given
length (`days` / `hours` feed morphcast.licensing.issue_token; `tier`
matches licensectl's --tier choices so `licensectl inspect` shows
server-issued keys with the right tier).

`price_usd` is what crypto (NOWPayments) charges — it converts to the
buyer's coin at checkout. `price_ngn` is the Paystack price in naira; switch
PAYSTACK_CURRENCY if your account settles in USD/GHS/ZAR instead (see
paystack_amount_subunit below).
"""

from __future__ import annotations

PLANS: dict[str, dict] = {
    "starter": {
        "label": "Starter — 30 days",
        "days": 30, "hours": 0, "tier": "standard",
        "price_usd": 5.0,
        "price_ngn": 7500.0,
    },
    "pro": {
        "label": "Pro — 90 days",
        "days": 90, "hours": 0, "tier": "pro",
        "price_usd": 12.0,
        "price_ngn": 18000.0,
    },
    "studio": {
        "label": "Studio — 1 year",
        "days": 365, "hours": 0, "tier": "studio",
        "price_usd": 40.0,
        "price_ngn": 60000.0,
    },
}

# Paystack subunits: kobo / cents / pesewas — every commonly supported
# currency here is 1/100. Add a different factor if you ever pick one that
# is not (e.g. UGX).
_SUBUNIT_FACTOR = {"NGN": 100, "USD": 100, "GHS": 100, "ZAR": 100, "KES": 100}


def plan_or_none(plan_id: str) -> dict | None:
    return PLANS.get(plan_id)


def paystack_amount_subunit(plan: dict, currency: str) -> int:
    """Paystack wants integer subunits (kobo for NGN, cents for USD, ...)."""
    factor = _SUBUNIT_FACTOR.get(currency.upper())
    if factor is None:
        raise ValueError(f"unsupported Paystack currency: {currency}")
    price_field = "price_ngn" if currency.upper() == "NGN" else "price_usd"
    return int(round(float(plan[price_field]) * factor))
