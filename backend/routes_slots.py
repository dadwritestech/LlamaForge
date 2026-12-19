"""Multi-model slots, per-model builds and their processes.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import builds, config, prebuilt, router_ctl, slotctl, slots

import routes as R


def _slots_on(c=None):
    """Loads go through the planner only on a router LlamaForge started with a
    pool. The runner's router (or one started before the setting was turned on)
    holds one model and evicts by itself; plans for a pool that isn't running
    would be fiction. ik_llama has no router mode at all."""
    c = c or R.cfg()
    return (bool(c.get("multi_model")) and c.get("active_engine", "llamacpp") == "llamacpp"
            and router_ctl.running_pool(R.LOGDIR) is not None)


def _installs(c=None):
    return prebuilt.list_installs(R.ENGINES_DIR, R._active_server_bin(c))


def pinned_bin(mid):
    """(server_bin, "") when mid runs in its own process, (None, "") when the
    router serves it, (None, why) for a pin that can't be honoured. Lists the
    installs only for a model that has a pin: the dashboard poll asks this."""
    c = R.cfg()
    pins = c.get("model_builds")
    if not isinstance(pins, dict) or not pins.get(mid):
        return None, ""
    return builds.pinned_bin(mid, c, R._installs(c))


def _slotted(mid):
    """Loads of mid go through the slot manager: on a pool, or when it runs on
    a build of its own (its own process, single-model mode too). A pin that
    can't be honoured goes there as well, to be refused - never to the router,
    whose build may be the reason for the pin."""
    if R._slots_on():
        return True
    sbin, err = pinned_bin(mid) if mid else (None, "")
    return bool(sbin or err)


def _stop_procs():
    """Single-model mode: a router load replaces whatever runs in its own process."""
    for mid in list(R.PROCS.status()):
        R.SLOTS.unload(mid)


def post_model_build(req):
    """Pin a model to a build: {model, build}; build "" runs it on the router.
    A model that is up is unloaded, as a knob save does: it runs on the old
    build until it loads again."""
    body = req.body or {}
    mid, ref = body.get("model"), body.get("build", "")
    if not isinstance(mid, str) or not mid.strip() or mid.strip() == "*":
        raise R.ApiError(400, "a model id is required")
    if mid not in config.read_sections():
        raise R.ApiError(404, f"unknown model: {mid}")
    c = R.cfg()
    err = builds.validate(ref, c, R._installs(c))
    if err:
        raise R.ApiError(400, err)
    pins = c.get("model_builds") if isinstance(c.get("model_builds"), dict) else {}
    if pins.get(mid, "") == ref:
        return 200, {"ok": True, "build": ref, "changed": False, "was_running": False}
    running = (R._model_status(mid) or {}).get("value") in slotctl.RUNNING + ("loading",)
    if running:
        code, out = R._unload_and_wait(mid)
        if code != 200:
            raise R.ApiError(409, f"{mid} is still up on its old build: "
                                f"{out.get('error') or 'unload failed'}")

    def apply(conf):
        p = conf.get("model_builds") if isinstance(conf.get("model_builds"), dict) else {}
        if ref:
            p[mid] = ref
        else:
            p.pop(mid, None)
        conf["model_builds"] = p
    config.mutate(apply)
    return 200, {"ok": True, "build": ref, "changed": True, "was_running": running}


def _slot_role(v):
    if v in (None, ""):
        return "main"
    if v not in ("main", "worker"):
        raise R.ApiError(400, "role must be main or worker")
    return v


def _slot_load(body, mid):
    if not mid:
        raise R.ApiError(400, "model is required")
    return R.SLOTS.load(mid, _slot_role(body.get("role")), bool(body.get("evict")), wait=True)


def _slot_error(out):
    if out.get("ok"):
        return ""
    return out.get("error") or out.get("reason") or "load refused"


def get_slots(req):
    c = R.cfg()
    on = R._slots_on(c)
    return 200, {"enabled": on, "multi_model": bool(c.get("multi_model")),
                 "pool": router_ctl.running_pool(R.LOGDIR),
                 "restart_needed": bool(c.get("multi_model")) and not on,
                 "main": R.SLOTS._main(), "loaded": R.SLOTS.loaded() if on else []}


def _slots_state(c):
    """The slots part of /api/state: roles, where our loads went, and the
    settings. Built for the 4-second poll - config and two small files, never
    the planner or nvidia-smi."""
    on = R._slots_on(c)
    llama = c.get("active_engine", "llamacpp") == "llamacpp"
    s = c.get("slots") if isinstance(c.get("slots"), dict) else {}
    main = s.get("main") if on and isinstance(s.get("main"), str) else ""
    cap = c.get("slot_cap")
    head = c.get("slot_headroom_mib")
    return {"enabled": on, "engine_ok": llama, "main": main,
            "restart_needed": bool(c.get("multi_model")) and llama and not on,
            "devices": R.SLOTS.devices() if on else {},
            "footprints": R.SLOTS.footprints() if on else {},
            "settings": {"multi_model": bool(c.get("multi_model")),
                         "slot_cap": cap if R._v_int(slots.CAP_MIN, slots.CAP_MAX)(cap)
                         is not None else slots.CAP_DEFAULT,
                         "slot_headroom_mib": head if R._v_int(0, 32768)(head) is not None
                         else slots.DEFAULT_HEADROOM_MIB,
                         "slot_autoload": bool(c.get("slot_autoload"))},
            "cap_range": [slots.CAP_MIN, slots.CAP_MAX]}


def post_slots_apply(req):
    """Restart the router with the pool the settings ask for (the one running
    was started single, by run.ps1 / run.sh or before the setting)."""
    with R._ROUTER_LIFECYCLE_LOCK:
        restarted, err = R._sync_router_pool(R.cfg())
    return (500 if err else 200), {"ok": not err, "restarted": restarted, "error": err or ""}


def get_slots_plan(req):
    mid = req.q("model")
    if not mid:
        raise R.ApiError(400, "model is required")
    return 200, R.SLOTS.plan(mid, _slot_role(req.q("role") or "worker"))


def post_slots_main(req):
    R.SLOTS.set_main(req.body.get("model") or "")
    return 200, {"ok": True, "main": req.body.get("model") or ""}
