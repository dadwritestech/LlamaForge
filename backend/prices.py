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


# ------------------------------------------------------------- window + payload
def window_since(window, today):
    """Earliest ISO day included in `window` (None = everything)."""
    n = {"today": 0, "7d": 6, "30d": 29}.get(window)
    if n is None:
        return None
    return (today - timedelta(days=n)).isoformat()


def settings_from_cfg(cfg):
    return {"headline": cfg.get("price_headline") or "",
            "baselines": dict(cfg.get("price_baselines") or {}),
            "hidden": list(cfg.get("price_hidden") or [])}


def _brief(m):
    return {"id": m["id"], "vendor": m["vendor"], "label": m["label"], "tier": m["tier"]}


def visible_models(models, settings):
    """Models that get a chip: not hidden, and when a vendor has a valid pinned
    model only that one. A pin naming an unknown model is ignored."""
    hidden = set(settings.get("hidden") or [])
    pins = settings.get("baselines") or {}
    ids = {}
    for m in models:
        ids.setdefault(m["vendor"], set()).add(m["id"])
    out = []
    for m in models:
        if m["vendor"] in hidden:
            continue
        pin = pins.get(m["vendor"])
        if pin and pin != "auto" and pin in ids[m["vendor"]] and pin != m["id"]:
            continue
        out.append(m)
    return out


def pick_headline(models, pinned=""):
    """The pinned model if it exists, else the cheapest flagship (cheapest of
    all when there is none). Cheapest = input + output list price today, so
    the headline claim stays conservative."""
    by_id = {m["id"]: m for m in models}
    if pinned in by_id:
        return by_id[pinned]
    pool = [m for m in models if m["tier"] == "flagship"] or list(models)
    if not pool:
        return None
    return min(pool, key=lambda m: m["history"][-1]["in_per_m"] + m["history"][-1]["out_per_m"])


def window_tokens(ledger, since):
    if since is None:
        return {"prompt": ledger["totals"]["prompt"], "generated": ledger["totals"]["generated"]}
    p = g = 0
    for d in ledger["days"]:
        if d["date"] >= since:
            p += d.get("prompt", 0)
            g += d.get("generated", 0)
    return {"prompt": p, "generated": g}


def build_payload(table, source, cfg, ledger, window="all", today=None, now=None, gpu_names=()):
    """The /api/prices body. `ledger` is stats.TRACKER.ledger()."""
    today = today or date.today()
    now = time.time() if now is None else now
    window = window if window in WINDOWS else "all"
    since = window_since(window, today)
    settings = settings_from_cfg(cfg)

    def est(m):
        return {**_brief(m), **estimate_model(m, ledger["days"], ledger["undated"], since)}

    head = pick_headline(table["models"], settings["headline"])
    return {
        "window": window,
        "updated": table["updated"],
        "source": source,
        "checked_at": cfg.get("price_checked_at") or 0,
        "refresh_enabled": bool(cfg.get("price_refresh")),
        "stale": now - float(cfg.get("price_checked_at") or 0) > STALE_SECS,
        "totals": window_tokens(ledger, since),
        "headline": est(head) if head else None,
        "chips": [est(m) for m in visible_models(table["models"], settings)],
        "models": [_brief(m) for m in table["models"]],
        "plans": table.get("plans", []),
        "settings": settings,
        "payback_settings": cfg.get("payback") or {},
        "gpu_names": list(gpu_names),
    }
