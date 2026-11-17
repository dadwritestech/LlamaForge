"""Cloud-cost equivalent: what the tokens a user ran locally would have cost on
cloud APIs. Prices come from a small `prices.json` that Fineprint publishes
(schema 1); LlamaForge never scrapes vendor pages. A bundled seed keeps the
panel working offline and with the refresh switched off.

Pure functions up to `build_payload`; the cached network call lives below it.
Pure stdlib.
"""
import json, math, os, re, threading, time, urllib.request
from datetime import date, timedelta

import atomicio, config

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUNDLED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prices_bundled.json")
CACHE   = os.path.join(ROOT, "prices.json")
FEED_URL = "https://dadwritestech.github.io/fineprint/prices.json"

SCHEMA     = 1
MAX_MODELS = 200
MAX_PLANS  = 50
MAX_HISTORY = 200
MAX_PRICE  = 10_000.0          # USD per 1M tokens, or per month for a plan
MAX_BYTES  = 512 * 1024
STALE_SECS = 7 * 86400
WINDOWS    = ("today", "7d", "30d", "all")

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------- validation
def _is_date(v):
    if not isinstance(v, str) or not _DATE.match(v):
        return False
    try:
        date.fromisoformat(v)
        return True
    except ValueError:
        return False


def _num(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) and 0 < v <= MAX_PRICE)


def _text(v):
    return isinstance(v, str) and 0 < len(v) <= 120


def validate(doc):
    """"" when `doc` is an acceptable schema-1 table, else a short reason."""
    if not isinstance(doc, dict):
        return "not an object"
    if doc.get("schema") != SCHEMA:
        return "unsupported schema"
    if not _is_date(doc.get("updated")):
        return "bad updated date"
    models, plans = doc.get("models"), doc.get("plans", [])
    if not isinstance(models, list) or not 1 <= len(models) <= MAX_MODELS:
        return "bad models list"
    if not isinstance(plans, list) or len(plans) > MAX_PLANS:
        return "bad plans list"
    seen = set()
    for m in models:
        if not isinstance(m, dict):
            return "bad model"
        for k in ("vendor", "id", "label"):
            if not _text(m.get(k)):
                return f"bad model {k}"
        if m.get("tier") not in ("flagship", "budget"):
            return "bad tier"
        if m["id"] in seen:
            return "duplicate model id"
        seen.add(m["id"])
        h = m.get("history")
        if not isinstance(h, list) or not 1 <= len(h) <= MAX_HISTORY:
            return "bad history"
        prev = ""
        for e in h:
            if not isinstance(e, dict) or not _is_date(e.get("from")):
                return "bad history date"
            if e["from"] <= prev:
                return "history not ascending"
            prev = e["from"]
            if not _num(e.get("in_per_m")) or not _num(e.get("out_per_m")):
                return "bad price"
        if m.get("until") is not None and not _is_date(m["until"]):
            return "bad until date"
    for p in plans:
        if not isinstance(p, dict):
            return "bad plan"
        for k in ("vendor", "id", "label"):
            if not _text(p.get(k)):
                return f"bad plan {k}"
        if not _num(p.get("monthly_usd")):
            return "bad plan price"
    return ""


# ---------------------------------------------------------------- cost math
def price_at(model, day=None):
    """(history entry, approx). day=None -> the current (last) entry. A day
    before the model's first known price uses that first entry, approximate."""
    h = model["history"]
    if day is None:
        return h[-1], False
    if day < h[0]["from"]:
        return h[0], True
    cur = h[0]
    for e in h:
        if e["from"] <= day:
            cur = e
        else:
            break
    return cur, False


def cost_usd(entry, prompt, generated):
    return ((prompt or 0) * entry["in_per_m"] + (generated or 0) * entry["out_per_m"]) / 1e6


def estimate_model(model, days, undated=None, since=None):
    """{"usd", "approx"} for one model over dated days (each {"date",
    "prompt", "generated"}), keeping days >= since. Tokens recorded before the
    per-day ledger existed ("undated") count only when since is None, at the
    model's earliest known price."""
    usd, approx = 0.0, False
    for d in days:
        if since and d["date"] < since:
            continue
        e, a = price_at(model, d["date"])
        usd += cost_usd(e, d.get("prompt", 0), d.get("generated", 0))
        approx = approx or a
    if since is None and undated and (undated.get("prompt") or undated.get("generated")):
        usd += cost_usd(model["history"][0], undated.get("prompt", 0), undated.get("generated", 0))
        approx = True
    return {"usd": usd, "approx": approx}
