"""Model verbs: load, unload, save, delete, unregister, vision.

These dispatch on the model's own backend, so a third engine needs an entry in
backends.Registry rather than a duplicate of every route. The engine-specific
paths (/api/load, /api/vllm/load, ...) remain as aliases: they are what the
shipped dashboard and any existing scripts call.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import backends, config

import routes as R


def _backend_for(req):
    mid = req.body.get("model", "")
    return mid, R.REGISTRY.for_model(mid, req.body.get("backend", ""))


def post_model_load(req):
    mid, backend = R._backend_for(req)
    if backend.name == "llamacpp" and R._slotted(mid):
        status, out = R._slot_load(req.body, mid)
        return status, dict(out, error=R._slot_error(out), backend=backend.name)
    if backend.name == "llamacpp":
        R._stop_procs()
    ok, err = backend.load(mid)
    return (200 if ok else 400), {"ok": ok, "error": err, "backend": backend.name}


def post_model_unload(req):
    mid, backend = R._backend_for(req)
    if backend.name == "llamacpp" and (R._slots_on() or R.PROCS.has(mid)):
        status, out = R.SLOTS.unload(mid)
        return status, dict(out, error=out.get("error", ""), backend=backend.name)
    ok, err = backend.unload(mid)
    return (200 if ok else 400), {"ok": ok, "error": err, "backend": backend.name}


def post_model_save(req):
    mid, backend = R._backend_for(req)
    out = backend.save(mid, R._clean_settings(req.body.get("settings", {})))
    return 200, {"ok": True, "backend": backend.name, **out}


def post_model_delete(req):
    mid, backend = R._backend_for(req)
    try:
        ok, err = backend.delete(mid)
    except backends.Unsupported as e:
        raise R.ApiError(400, str(e))
    if ok:
        if backend.name in config.PRESET_ENGINES:
            R._reconcile_preset_binding(mid, {}, backend.name)
            config.prune_binding(mid, backend.name)
            config.prune_vision(mid, backend.name)
    return (200 if ok else 500), {"ok": ok, "error": err, "backend": backend.name}


def post_model_unregister(req):
    """Remove a llama-family registry entry without deleting its GGUF file."""
    mid, backend = R._backend_for(req)
    if not mid or mid == "*":
        raise R.ApiError(400, "a model id is required")
    if backend.name not in config.PRESET_ENGINES:
        raise R.ApiError(400, "vLLM models use Delete; unregister is for GGUF registries")
    path = config.ini_path(backend.name)
    if mid not in config.read_sections(path):
        raise R.ApiError(404, "model is not registered")

    status, data = R.router("/models")
    loaded = any(
        m.get("id") == mid and (m.get("status") or {}).get("value") == "loaded"
        for m in data.get("data", []) if status == 200
    )
    if loaded:
        unload_status, unload_out = R.router("/models/unload", "POST", {"model": mid})
        if unload_status != 200:
            detail = (unload_out or {}).get("error", "router refused to unload it")
            raise R.ApiError(409, f"model is still loaded: {detail}")
    if not config.remove_section(mid, path):
        raise R.ApiError(409, "model registry changed; reload and try again")
    R._reconcile_preset_binding(mid, {}, backend.name)
    config.prune_binding(mid, backend.name)
    config.prune_vision(mid, backend.name)
    R.reload_presets()
    return 200, {"ok": True, "backend": backend.name}


def post_save(req):
    mid = req.body.get("model")
    clean = R._clean_settings(req.body.get("settings", {}))
    running = R._apply_knobs_and_reload(mid, clean)
    return 200, {"ok": True, "was_running": running}


def post_model_vision(req):
    """Vision on/off for one model; the projector file is never touched."""
    mid, on = req.body.get("model"), req.body.get("on")
    if not mid or not isinstance(mid, str) or mid == "*":
        raise R.ApiError(400, "a model id is required")
    if not isinstance(on, bool):
        raise R.ApiError(400, "on must be true or false")
    try:
        out = config.set_vision(mid, on)
    except ValueError as e:
        raise R.ApiError(400, str(e))
    running = R._apply_knobs_and_reload(mid, {})
    return 200, {"ok": True, "vision": out["vision"], "was_running": running}


def post_load(req):
    if R._slotted(req.body.get("model")):
        status, out = R._slot_load(req.body, req.body.get("model"))
        # the shape the router answers in, which is what the dashboard reads
        res = dict(out, success=bool(out.get("ok")))
        if not out.get("ok"):
            res["error"] = {"message": R._slot_error(out)}
        return status, res
    R._stop_procs()
    code, res = R.router("/models/load", "POST", {"model": req.body.get("model")})
    return (200 if code == 200 else 400), res


def post_unload(req):
    if R._slots_on() or R.PROCS.has(req.body.get("model")):
        status, out = R.SLOTS.unload(req.body.get("model"))
        res = dict(out, success=bool(out.get("ok")))
        if not out.get("ok"):
            res["error"] = {"message": out.get("error") or "unload failed"}
        return status, res
    code, res = R.router("/models/unload", "POST", {"model": req.body.get("model")})
    return (200 if code == 200 else 400), res


def _router_loaded_ids(states=("loaded", "loading", "sleeping")):
    st, data = R.router("/models")
    return [m["id"] for m in data.get("data", [])
            if st == 200 and m.get("id") != "default"
            and m.get("status", {}).get("value") in states]


def post_unload_all(req):
    loaded = R._router_loaded_ids()
    slotted = R._slots_on()
    for mid in loaded:
        if slotted:
            R.SLOTS.unload(mid)
        else:
            R.router("/models/unload", "POST", {"model": mid})
    procs = [m for m in R.PROCS.status() if m not in loaded]
    for mid in procs:
        R.SLOTS.unload(mid)
    return 200, {"ok": True, "unloaded": loaded + procs}
