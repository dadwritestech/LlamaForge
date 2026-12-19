"""Engine switching, prebuilt llama.cpp installs and trying a llama.cpp PR.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import backends, builds, config, contextlib, hardware, os, prbench, prebuilt, profiles, prtry, re, router_ctl, slotctl, time

import routes as R


def post_engine_switch(req):
    with R._ROUTER_LIFECYCLE_LOCK:
        return _post_engine_switch_locked(req)


def _post_engine_switch_locked(req):
    """Switch the active engine (llamacpp / ikllama) and restart the router.

    Validate the binary BEFORE persisting. `active_engine` steers ini_path(),
    schema() and the model list, so writing it for an engine that cannot start
    leaves the panel pointed at nothing - and the failure only shows up later,
    somewhere else."""
    engine = req.body.get("engine", "llamacpp")
    if engine not in backends.LLAMA_FAMILY:
        raise R.ApiError(400, f"unknown engine: {engine}")
    c = R.cfg()
    current = c.get("active_engine", "llamacpp")
    sbin = R._active_server_bin(dict(c, active_engine=engine))
    if not sbin or not os.path.exists(sbin):
        return 200, {"ok": False, "active_engine": current,
                     "error": f"binary not found: {sbin or '(unset)'} — build {engine} first"}
    if not router_ctl.supports_router_mode(sbin):
        # ik_llama.cpp forked before router mode; it rejects --models-preset and
        # serves one model per process. Switching anyway would kill the router.
        return 200, {"ok": False, "active_engine": current,
                     "error": f"{engine} has no router mode (its llama-server rejects "
                              f"--models-preset), so LlamaForge cannot drive it as the "
                              f"router. Staying on {current}."}
    c = config.update({"active_engine": engine})
    ok, err = router_ctl.restart(sbin, config.ini_path(), c["router_port"],
                                 c.get("router_host", "127.0.0.1"),
                                 c.get("router_api_key", ""), R.LOGDIR,
                                 c.get("router_local_key", ""), R._router_pool(c, sbin),
                                 slot_save=R._el_slot_save(c))
    return 200, {"ok": ok, "active_engine": engine, "error": err}


def _activate_prebuilt(sbin):
    """Point llama.cpp at a prebuilt binary and (re)start the router on it.

    Unlike _record_server_bin this overwrites: installing or picking a build
    is an explicit user choice. Runs on the installer thread, hence update()."""
    with R._ROUTER_LIFECYCLE_LOCK:
        c = config.update({"server_bin": sbin, "active_engine": "llamacpp"})
        try:
            ok, err = router_ctl.restart(sbin, config.ini_path(), c["router_port"],
                                         c.get("router_host", "127.0.0.1"),
                                         c.get("router_api_key", ""), R.LOGDIR,
                                         c.get("router_local_key", ""), R._router_pool(c, sbin),
                                         slot_save=R._el_slot_save(c))
        except Exception as e:
            ok, err = False, str(e)
        return ok, err


def _protected_installs():
    """Install dirs pruning must keep: the ones a launch profile or a model pins."""
    installs = prebuilt.list_installs(R.ENGINES_DIR)
    return sorted(set(profiles.pinned_dirs(config.get_profiles(), installs))
                  | set(builds.protected_dirs(R.cfg(), installs)))


def _prebuilt_latest(channel, force=False):
    now = time.time()
    with R._PREBUILT_LOCK:
        hit = R._PREBUILT_CACHE.get(channel)
        if hit and hit[0] > now and not force:
            return hit[1]
    plat, gpus, driver = prebuilt._detect()
    try:
        rel = prebuilt.resolve(channel, plat=plat, gpus=gpus, driver=driver)
        pick = prebuilt.choose(rel["assets"], plat, gpus, driver)
        size = sum(int((a or {}).get("size") or 0) for a in (pick["bin"], pick["cudart"]))
        out = {"ok": True, "tag": rel["tag"], "label": rel["label"],
               "published": rel["published"], "variant": pick["variant"],
               "reason": pick["reason"], "alternatives": pick["alternatives"],
               "download_bytes": size}
        ttl = R.PREBUILT_TTL
    except Exception as e:
        out, ttl = {"ok": False, "error": str(e)}, R.PREBUILT_FAIL_TTL
    out.update(platform="-".join(plat), driver_cuda=".".join(map(str, driver)) if driver else "",
               gpus=[g.get("name", "") for g in gpus])
    with R._PREBUILT_LOCK:
        R._PREBUILT_CACHE[channel] = (now + ttl, out)
    return out


def _build_num(tag):
    m = re.match(r"^b(\d+)$", tag or "")
    return int(m.group(1)) if m else -1


def get_engine_prebuilt(req):
    channel = req.q("channel") or R.cfg().get("prebuilt_channel", "nightly")
    if channel not in prebuilt.CHANNELS:
        raise R.ApiError(400, f"unknown channel: {channel}")
    active = R.cfg().get("server_bin", "")
    installs = prebuilt.list_installs(R.ENGINES_DIR, active)
    latest = _prebuilt_latest(channel, force=req.flag("force"))
    current = next((i for i in installs if i["active"]), None)
    return 200, {
        "channel": channel,
        "latest": latest,
        "installs": installs,
        "active_bin": active,
        "using_prebuilt": bool(current),
        # bNNNN tags compare numerically; anything else never claims "newer"
        "update_available": bool(latest.get("ok") and current and
                                 _build_num(latest["tag"]) > _build_num(current.get("tag"))),
    }


def get_engine_prebuilt_status(req):
    s = R.PREBUILT.progress()
    s["log"] = R.PREBUILT.tail(120)
    return 200, s


def post_engine_prebuilt_install(req):
    channel = req.body.get("channel") or "nightly"
    if channel not in prebuilt.CHANNELS:
        raise R.ApiError(400, f"unknown channel: {channel}")
    variant = req.body.get("variant") or None
    config.update({"prebuilt_channel": channel})
    started = R.PREBUILT.start(channel, variant)
    with R._PREBUILT_LOCK:
        R._PREBUILT_CACHE.clear()
    return 200, {"started": started}


def post_engine_prebuilt_cancel(req):
    return 200, {"cancelled": R.PREBUILT.cancel()}


def post_engine_prebuilt_use(req):
    """Switch to an already-installed build (update rollback). Only directories
    list_installs() reports are accepted - never an arbitrary path."""
    want = os.path.normcase(os.path.abspath(req.body.get("dir") or ""))
    inst = next((i for i in prebuilt.list_installs(R.ENGINES_DIR)
                 if os.path.normcase(os.path.abspath(i["dir"])) == want), None)
    if not inst or not inst.get("server_bin"):
        raise R.ApiError(404, "no such installed build")
    if prtry.is_pr(inst):
        raise R.ApiError(400, "a PR build only runs the models you pin to it, never the router")
    ok, err = R._activate_prebuilt(inst["server_bin"])
    return 200, {"ok": ok, "error": err, "server_bin": inst["server_bin"]}


def _pr_installs():
    pins = R.cfg().get("model_builds")
    pins = pins if isinstance(pins, dict) else {}
    out = []
    for i in prebuilt.list_installs(R.ENGINES_DIR):
        if prtry.is_pr(i):
            name = os.path.basename(i["dir"])
            out.append({"name": name, "label": i.get("label") or name, "pr": i.get("pr"),
                        "sha": i.get("sha", ""), "author": i.get("author", ""),
                        "url": i.get("url", ""), "installed_at": i.get("installed_at"),
                        "ok": bool(i.get("server_bin")),
                        "models": sorted(m for m, ref in pins.items() if ref == name)})
    return out


def get_prtry(req):
    return 200, {"status": R.PRTRY.status(), "installs": _pr_installs(), "log": R.PRTRY.tail(120),
                 "ab": R.PRBENCH.status()}


@contextlib.contextmanager
def _ab_lease():
    """The GPUs to llama-bench alone: unload everything, load it back after."""
    loaded = list(R._game_loaded())
    R.post_unload_all(R.Req({}))
    try:
        yield
    finally:
        for mid in loaded:
            try:
                R._game_load(mid)
            except Exception:       # noqa: BLE001 - best effort, the user can load it
                pass


def post_prtry_ab(req):
    """{model, install}: llama-bench that model on your build, then on another
    installed build (a PR build or a release), same flags, with the GPUs
    cleared. Results in GET /api/prtry "ab"."""
    name, mid = req.body.get("install"), req.body.get("model")
    active = R._active_server_bin(R.cfg())
    inst = next((i for i in prebuilt.list_installs(R.ENGINES_DIR, active)
                 if os.path.basename(i["dir"]) == name), None)
    if not inst:
        raise R.ApiError(404, "no such build")
    if inst.get("active"):
        raise R.ApiError(400, "that's already your build; pick another one to compare")
    secs = config.read_sections()
    if not mid or mid == "*" or mid not in secs:
        raise R.ApiError(404, f"unknown model: {mid}")
    base_bench = prbench.bench_bin(active)
    if not base_bench:
        raise R.ApiError(400, "your build has no llama-bench next to llama-server; "
                            "build from source in Build / Update to get one")
    pr_bench = prbench.bench_bin(inst.get("server_bin") or os.path.join(inst["dir"], "llama-server.exe"))
    if not pr_bench:
        raise R.ApiError(400, "that build has no llama-bench next to llama-server")
    if R.PRTRY.status().get("running"):
        raise R.ApiError(409, "a PR build is running; compare when it's done")
    if R.PRBENCH.status().get("running"):
        raise R.ApiError(409, "a comparison is already running")
    forge = vars(R).get("FORGE")
    if forge is not None and forge.runner.running():
        raise R.ApiError(409, "Auto-Forge has the GPUs right now; try when it's done")
    settings = {**(secs.get("*") or {}), **secs[mid]}
    try:
        base_argv = prbench.argv(base_bench, settings)
        pr_argv = prbench.argv(pr_bench, settings)
    except ValueError as e:
        raise R.ApiError(400, str(e))
    label = f"PR #{inst['pr']}" if prtry.is_pr(inst) else (inst.get("tag") or name)
    R.PRBENCH.start({"pr": inst.get("pr"), "install": name, "model": mid, "label": label},
                  base_argv, pr_argv)
    return 200, {"started": True, "ab": R.PRBENCH.status()}


def post_prtry_look(req):
    try:
        return 200, R.PRTRY.look(req.body.get("pr"))
    except ValueError as e:
        raise R.ApiError(400, str(e))


def post_prtry_build(req):
    """{pr, sha}: build the commit the user was shown, or 409 if it moved."""
    try:
        info = R.PRTRY.look(str(req.body.get("pr", "")))
    except ValueError as e:
        raise R.ApiError(400, str(e))
    if info["sha"] != req.body.get("sha"):
        raise R.ApiError(409, f"PR #{info['number']} changed since you looked "
                            f"(now {info['sha'][:7]}); look again before building")
    if R.BUILDER_LLAMA.state.get("running") or R.BUILDER_IKLLAMA.state.get("running"):
        raise R.ApiError(409, "another build is running; try again when it's done")
    flags = R.cfg().get("cmake_flags") or hardware.recommend()["cmake_flags"]
    if not R.PRTRY.start(info, flags):
        raise R.ApiError(409, "a PR build is already running")
    return 200, {"started": True, "status": R.PRTRY.status()}


def post_prtry_cancel(req):
    R.PRTRY.cancel()
    return 200, {"status": R.PRTRY.status()}


def post_prtry_remove(req):
    """Remove a PR build: unload the models running on it, unpin them, delete it."""
    name = req.body.get("name")
    inst = next((i for i in _pr_installs() if i["name"] == name), None)
    if not inst:
        raise R.ApiError(404, "no such PR build")
    for mid in inst["models"]:
        if (R._model_status(mid) or {}).get("value") in slotctl.RUNNING + ("loading",):
            code, out = R._unload_and_wait(mid)
            if code != 200:
                raise R.ApiError(409, f"{mid} is still running on it: {out.get('error') or 'unload failed'}")

    def unpin(conf):
        p = conf.get("model_builds") if isinstance(conf.get("model_builds"), dict) else {}
        conf["model_builds"] = {m: r for m, r in p.items() if r != name}
    config.mutate(unpin)
    try:
        d = R.PRTRY.remove(name)
    except ValueError as e:
        raise R.ApiError(404, str(e))
    if os.path.exists(d):
        raise R.ApiError(409, "some files are still in use; close anything using that build and try again")
    return 200, {"removed": name, "unpinned": inst["models"]}
