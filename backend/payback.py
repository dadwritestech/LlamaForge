"""GPU payback meter: how much of what the user paid for their GPUs the local
tokens have already "earned back" at cloud list prices.

Honest on purpose: only days on/after the purchase date count, and the
electricity the GPUs drew (when the user gave a $/kWh) is subtracted. All of
the inputs are private settings; they never leave this machine. Pure stdlib.
"""
import math
from datetime import date, timedelta

import prices

MAX_GPUS = 16
MAX_PAID = 1_000_000.0
MAX_KWH  = 10.0


def _money(v, cap):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v) and 0 <= v <= cap)


def clean(v):
    """The cleaned `payback` settings dict, or None when `v` is unacceptable.
    {"paid": {gpu_name: usd}, "since": "YYYY-MM-DD" | "", "kwh_usd": n >= 0}.
    Only the keys present are returned; {} clears everything."""
    if not isinstance(v, dict):
        return None
    out = {}
    if "paid" in v:
        p = v["paid"]
        if not isinstance(p, dict) or len(p) > MAX_GPUS:
            return None
        paid = {}
        for name, amount in p.items():
            if not isinstance(name, str) or not 0 < len(name) <= 120:
                return None
            if amount in (None, ""):
                continue
            if not _money(amount, MAX_PAID):
                return None
            if amount > 0:
                paid[name] = float(amount)
        out["paid"] = paid
    if "since" in v:
        s = v["since"]
        if s not in ("", None) and not prices._is_date(s):
            return None
        out["since"] = s or ""
    if "kwh_usd" in v:
        k = v["kwh_usd"]
        if k in (None, ""):
            k = 0
        if not _money(k, MAX_KWH):
            return None
        out["kwh_usd"] = float(k)
    return out


def build(pb, model, ledger, today):
    """The meter, or None when no GPU price was entered. `model` is the
    headline model (conservative by default); `ledger` is stats' ledger()."""
    pb = pb or {}
    paid = sum((pb.get("paid") or {}).values())
    if paid <= 0 or model is None:
        return None
    since = pb.get("since") or None
    kwh_usd = float(pb.get("kwh_usd") or 0)

    base = 0.0
    if since is None:                       # undated tokens: earliest known price
        u = ledger["undated"]
        base = prices.cost_usd(model["history"][0], u.get("prompt", 0), u.get("generated", 0))
    saved, energy, series = base, 0.0, []
    for d in ledger["days"]:
        if since and d["date"] < since:
            continue
        e, _ = prices.price_at(model, d["date"])
        s = prices.cost_usd(e, d.get("prompt", 0), d.get("generated", 0))
        w = (d.get("wh", 0.0) / 1000.0) * kwh_usd
        saved += s
        energy += w
        series.append((d["date"], s - w))
    net = saved - energy

    paid_off_on, run = None, base
    if base >= paid:
        paid_off_on = series[0][0] if series else None
    else:
        for dt, n in series:
            run += n
            if run >= paid:
                paid_off_on = dt
                break

    cutoff = (today - timedelta(days=29)).isoformat()
    recent_days = [dt for dt, _ in series if dt >= cutoff]
    recent = sum(n for dt, n in series if dt >= cutoff)
    # a young ledger must not be diluted over 30 days it never had
    start = min(recent_days) if recent_days else cutoff
    if since and since > start:
        start = since
    elapsed = (today - date.fromisoformat(start)).days + 1
    rate = recent / float(max(1, min(30, elapsed)))
    eta = None
    if net < paid and rate > 0:
        eta = int(math.ceil((paid - net) / rate))

    return {"paid": paid, "saved": saved, "energy": energy, "net": net,
            "pct": max(0.0, net / paid * 100.0),
            "ahead": max(0.0, net - paid),
            "paid_off_on": paid_off_on, "eta_days": eta,
            "gpus": sorted((pb.get("paid") or {}).keys()),
            "since": since or "", "has_energy": kwh_usd > 0}
