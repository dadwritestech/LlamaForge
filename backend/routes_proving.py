"""The proving ground and its overnight scheduler.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import arena, proving, slotctl, stats

import routes as R


def _proving_ask(mid, prompt):
    body = dict(arena.request_body(mid, prompt), max_tokens=proving.MAX_TOKENS)
    code, res = R._router_openai(body, base=R._model_base(mid))
    if code != 200:
        raise RuntimeError(R._router_error(res, f"HTTP {code}"))
    out = arena.reply(res)
    return {"text": out["text"], "tok_s": out["tok_s"], "cut": out["cut"]}


def _proving_release():
    """After a run: unload what it loaded, so the GPUs are as the user left them."""
    for mid in sorted(R._ARENA_LOADED):
        try:
            if (R._model_status(mid) or {}).get("value") in slotctl.RUNNING:
                R._unload_and_wait(mid)
        except Exception:
            pass
        R._ARENA_LOADED.discard(mid)


def get_proving(req):
    """Checked tasks: run status, stored scores per model, and each model's
    verdict against the daily driver (the main slot's model)."""
    models = proving.load()["models"]
    results, scores = {}, {}
    for mid, run in models.items():
        if isinstance(run, dict) and isinstance(run.get("results"), dict):
            results[mid] = run["results"]
            scores[mid] = dict(proving.score(run["results"]), at=run.get("at"))
    driver = R.SLOTS._main() or None
    verdicts = {}
    for mid in results:
        v = proving.verdict(results, mid, driver)
        if v:
            verdicts[mid] = v
    return 200, {"status": R.PROVING.status(), "models": R._arena_models(),
                 "tasks": [{"id": t["id"], "cat": t["cat"]} for t in proving.TASKS],
                 "categories": list(proving.CATEGORIES), "driver": driver,
                 "scores": scores, "results": results, "verdicts": verdicts,
                 "gpus": R._gpu_short_names(), "schedule": proving.load().get("schedule"),
                 "until": proving.UNTIL}


def post_proving_run(req):
    chat = R._arena_models()
    want = req.body.get("models") or chat
    if not isinstance(want, list) or any(m not in chat for m in want):
        raise R.ApiError(400, "pick chat models from this panel")
    if not want:
        raise R.ApiError(400, "no chat models to run")
    if not R.PROVING.start(want):
        raise R.ApiError(409, "a proving run is already going")
    return 200, {"status": R.PROVING.status()}


def post_proving_cancel(req):
    R.PROVING.cancel()
    return 200, {"status": R.PROVING.status()}


def _last_activity():
    """When any model last generated, from the stats poller (epoch, 0 if never)."""
    models = (stats.TRACKER.data or {}).get("models") or {}
    return max((m.get("last_used") or 0 for m in models.values() if isinstance(m, dict)), default=0)


def post_proving_schedule(req):
    """{at: "HH:MM" | null, models?: [...]}: run the checks tonight, or stop doing so."""
    at, models = req.body.get("at"), req.body.get("models")
    if models is not None and (not isinstance(models, list) or any(m not in R._arena_models() for m in models)):
        raise R.ApiError(400, "pick chat models from this panel")
    try:
        sched = proving.set_schedule(None, at, models)
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"schedule": sched, "until": proving.UNTIL}
