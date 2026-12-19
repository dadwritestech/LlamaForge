"""Panel-wide state, setup, builds, stats, prices, idle/service, network and docs.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import appinstall, config, desktopmode, docs, feed, hardware, idle, mcp_server, network_policy, ollama, os, osplat, payback, piinstall, prereqs, prices, rigcard, router_ctl, selfupdate, service, starters, stats, time, version
from builder import BuildManager
from datetime import date

import routes as R


def get_state(req):
    c = R.cfg()
    s = R.REGISTRY.state()
    s["gpus"] = R._GPU_TELEMETRY.get()
    s["ram"] = osplat.ram_usage()
    s["config"] = _public_config(c)
    s["platform"] = osplat.current()
    s["vllm_supported"] = R.VLLM_SUPPORTED
    s["backends"] = [b.name for b in R.REGISTRY.enabled()]
    s["active_engine"] = c.get("active_engine", "llamacpp")
    s["chat_port"] = desktopmode.port(c, "chat_port", 8091)
    s["config_error"] = config.LOAD_ERROR
    s["version"] = version.VERSION
    s["slots"] = R._slots_state(c)
    s["game_mode"] = R.GAMEMODE.status()
    s["router_watchdog"] = R.WATCHDOG.status()
    s["elastic"] = R.ELASTIC.status()
    s["onboarding"] = {
        "server_bin_ok": bool(c.get("server_bin")) and os.path.exists(c["server_bin"]),
        "model_count": len(s["models"]),
        "ui_mode": c.get("ui_mode", "lite"),
        "onboarded": bool(c.get("onboarded", False)),
    }
    return 200, s


def _public_config(c):
    """Allowlisted browser state. Secret material is available only through
    deliberate client/agent/network POST actions."""
    return network_policy.public_config(c)


def get_schema(req):
    return 200, R.schema()


def get_gpus(req):
    return 200, {"gpus": R._GPU_TELEMETRY.get(), "ram": osplat.ram_usage()}


def get_setup(req):
    return 200, {"prereqs": prereqs.status(), "hardware": hardware.recommend()}


def get_build_info(req):
    c = R.cfg()
    target = req.q("target") or "llamacpp"
    builder = R._builder_for(target)
    if target == "ikllama":
        src = c.get("ik_llama_src", "")
        remote = c.get("ik_llama_git_remote", "https://github.com/ikawrakow/ik_llama.cpp")
        saved_flags = c.get("ik_llama_cmake_flags", {})
    else:
        src = c["llama_src"]
        remote = c.get("git_remote", "https://github.com/ggml-org/llama.cpp")
        saved_flags = c.get("cmake_flags", {})
    return 200, {
        "target": target,
        "current": builder.current_commit(src),
        "updates": builder.check_updates(src, force=req.flag("force")),
        "recommended_flags": hardware.recommend()["cmake_flags"],
        "saved_flags": saved_flags,
        "remote": remote,
    }


def get_build_log(req):
    target = req.q("target") or "llamacpp"
    builder = R._builder_for(target)
    s = dict(builder.state)
    s["log"] = builder.tail(300)
    s["target"] = target
    return 200, s


def _path_key(p):
    return str(p or "").replace("\\", "/").lower()


def get_starters(req):
    """Starter downloads sized to this GPU, plus the Ollama models this machine
    already has that aren't in models.ini yet (a manifest read, no drive walk)."""
    vram = R.total_vram_mib()
    have = {_path_key(s.get("model")) for s in config.read_sections().values()}
    mine = [e for e in ollama.entries() if _path_key(e["model"]) not in have]
    return 200, {"vram_mib": vram, "starters": starters.pick(vram), "ollama": mine}


def get_router_log(req):
    return 200, {"log": R.router_log_tail(400)}


def get_stats(req):
    return 200, stats.TRACKER.summary()


def get_rig(req):
    """The rig card: GPUs, RAM, OS, version, the most-used models and their
    measured speed. rigcard keeps paths and markup out of it."""
    return 200, rigcard.build(R._GPU_TELEMETRY.get(), osplat.ram_usage(), osplat.current(),
                              version.VERSION, stats.TRACKER.summary())


def _idle_supported():
    c = R.cfg()
    if c.get("active_engine") == "ikllama":      # no router mode, so no [*] to pass it
        return False
    sbin = c.get("server_bin", "")
    return bool(sbin) and router_ctl.supports_sleep_idle(sbin)


def get_idle(req):
    """Sleep idle models (idle.py): whether this build can, and the minutes set."""
    return 200, {"supported": _idle_supported(), "minutes": idle.minutes(config.read_sections())}


def get_service(req):
    """Start at login (service.py): set up or not, and whether this OS can."""
    try:
        return 200, {"supported": True, "on": service.status()}
    except service.Unsupported as e:
        return 200, {"supported": False, "on": False, "error": str(e)}


def post_service(req):
    """{on: bool}: write or remove the login entry for this install folder.
    Nothing is started or stopped now; it takes effect at the next login."""
    on = (req.body or {}).get("on")
    if not isinstance(on, bool):
        return 200, {"ok": False, "error": "on must be true or false"}
    try:
        msg = service.enable(R.ROOT) if on else service.disable()
    except (service.Unsupported, ValueError, OSError) as e:
        return 200, {"ok": False, "error": str(e)}
    return 200, {"ok": True, "on": service.status(), "message": msg}


def post_idle(req):
    """Set [*] sleep-idle-seconds for every model and have the router re-read
    models.ini; a loaded model picks it up at its next load."""
    if not _idle_supported():
        return 200, {"ok": False, "error": "this llama.cpp build has no --sleep-idle-seconds; update it in Build"}
    try:
        upd = idle.updates((req.body or {}).get("minutes"))
    except ValueError as e:
        return 200, {"ok": False, "error": str(e)}
    config.set_keys("*", upd)
    st, out = R.reload_presets()
    mins = idle.minutes(config.read_sections())
    if st != 200:
        return 200, {"ok": True, "minutes": mins, "warning": (out or {}).get("error") or "saved; the router reads it when it restarts"}
    return 200, {"ok": True, "minutes": mins}


def _last_used():
    with stats.TRACKER.lock:
        return ({mid: m.get("last_used") or 0 for mid, m in stats.TRACKER.data["models"].items()},
                stats.TRACKER.data.get("first_seen") or time.time())


def _network_status(c, running=None):
    assessment = network_policy.assess(
        c.get("router_host", "127.0.0.1"),
        c.get("router_api_key", ""))
    if running is None:
        running = router_ctl.is_running(c["router_port"])
    out = assessment.public()
    out.update({
        "port": c["router_port"],
        "lan_ip": router_ctl.lan_ip(),
        "router_running": bool(running),
        "listener_status": "listening" if running else "not_listening",
    })
    return out


def get_network(req):
    return 200, _network_status(R.cfg())


def get_feed(req):
    """"New this week": model support llama.cpp just merged (marked against the
    running engine's build) and whether a newer LlamaForge release is out."""
    force = req.flag("force")
    out = {"engine_build": feed.engine_build(R.cfg().get("server_bin", ""))}
    try:
        out["engine_news"] = feed.engine_news(feed.llama_releases(force), out["engine_build"])
    except Exception as e:
        out["engine_news"], out["engine_error"] = [], str(e)
    installed = appinstall.installed_version(R.ROOT)
    try:
        out["app"] = feed.app_update(installed, feed.app_latest(force))
    except Exception as e:
        out["app"] = {"installed": installed, "available": False, "error": str(e)}
    out["app"]["managed"] = installed is not None
    if desktopmode.ACTIVE:      # the desktop app updates itself; hide the in-panel updater
        out["app"]["managed"] = False
        out["app"]["managed_by"] = "desktop"
    out["app"]["job"] = R.APP_UPDATE.progress()
    return 200, out


def post_app_update(req):
    if desktopmode.ACTIVE:
        return 200, {"ok": False, "error": "the desktop app updates itself"}
    tag = (req.body or {}).get("tag", "")
    if not R.APP_UPDATE.start(tag):
        return 200, {"ok": False, "error": "an update is already running"}
    return 200, {"ok": True}


def post_app_restart(req):
    if R.APP_UPDATE.progress()["state"] != "done":
        return 200, {"ok": False, "error": "nothing to restart for"}
    selfupdate.restart(R.ROOT, osplat.current())
    return 200, {"ok": True}


def get_docs(req):
    return 200, docs.manifest()


def get_docs_page(req):
    pg = docs.page(req.q("slug"))
    if not pg:
        raise R.ApiError(404, "no such page")
    return 200, pg


def get_mcp_setup(req):
    """Client configs for LlamaForge's MCP server (backend/mcp_server.py)."""
    info = mcp_server.setup_info()
    info["pi"] = bool(mcp_server.pirun.locate(R.cfg().get("pi_bin") or ""))
    return 200, info


def get_pi_status(req):
    return 200, piinstall.status(R.cfg().get("pi_bin") or "")


def _pi_job(action):
    if not piinstall.start(action):
        raise R.ApiError(409, piinstall.BUSY)
    return 200, {"started": True}


def post_pi_install(req):
    return _pi_job("install")


def post_pi_remove(req):
    return _pi_job("remove")


def post_build_start(req):
    c = R.cfg()
    target = req.body.get("target", "llamacpp")
    builder = R._builder_for(target)
    if target == "ikllama":
        src = c.get("ik_llama_src", "")
        bdir = c.get("ik_llama_build_dir", "")
        flags = req.body.get("flags") or c.get("ik_llama_cmake_flags") or hardware.recommend()["cmake_flags"]
        config.update({"ik_llama_cmake_flags": flags})
    else:
        src = c["llama_src"]
        bdir = c["build_dir"]
        flags = req.body.get("flags") or c.get("cmake_flags") or hardware.recommend()["cmake_flags"]
        config.update({"cmake_flags": flags})
    # Answer an unset/bad path here rather than starting a build thread that can
    # only fail: the user gets the reason in the UI instead of a raw cmake error
    # in the build log ("No build directory specified for -B").
    bad = BuildManager.validate_paths(src, bdir)
    if bad:
        return 200, {"started": False, "target": target, "error": bad}
    ok = builder.start(src, bdir, flags, pull=req.body.get("pull", True))
    return 200, {"started": ok, "target": target}


def post_setup_install(req):
    ok, log = prereqs.install(req.body.get("tool", ""))
    return 200, {"ok": ok, "log": log}


def post_stats_reset(req):
    stats.TRACKER.reset()
    return 200, {"ok": True}


def get_prices(req):
    c = R.cfg()
    now = time.time()
    if prices.due(c, now):
        prices.refresh_async()                  # opt-in weekly check; never blocks the panel
    table, source = prices.load()
    names = [g.get("name") for g in R._GPU_TELEMETRY.get() if g.get("name")]
    ledger = stats.TRACKER.ledger()
    out = prices.build_payload(table, source, c, ledger, req.q("window", "all"), gpu_names=names)
    head = prices.pick_headline(table["models"], prices.settings_from_cfg(c)["headline"])
    out["payback"] = payback.build(c.get("payback"), head, ledger, date.today())
    return 200, out


def post_prices_refresh(req):
    ok, message = prices.refresh()
    return 200, {"ok": ok, "message": message}


def post_prices_settings(req):
    """Cloud-cost settings. Deliberately not in CONFIG_WRITABLE: these keys are
    private and are never echoed through the public config."""
    accepted, rejected = prices.clean_settings(req.body)
    if rejected and not accepted:
        raise R.ApiError(400, "not settable via /api/prices/settings: " + ", ".join(sorted(rejected)))
    if accepted:
        config.update(accepted)
    out = {"ok": True, "applied": sorted(accepted)}
    if rejected:
        out["rejected"] = sorted(rejected)
    return 200, out


def _network_error(error, secret):
    text = str(error or "")
    return text.replace(secret, "[redacted]") if secret else text


def post_network(req):
    with R._ROUTER_LIFECYCLE_LOCK:
        return _post_network_locked(req)


def _post_network_locked(req):
    current = R.cfg()
    try:
        mutation = network_policy.apply_request(current, req.body or {})
    except ValueError as e:
        raise R.ApiError(400, str(e))
    except Exception:
        raise R.ApiError(500, "network change could not be prepared") from None

    try:
        c = config.update({
            "router_host": mutation.router_host,
            "router_api_key": mutation.router_api_key,
        })
    except Exception:
        raise R.ApiError(500, "network settings could not be saved") from None
    try:
        sbin = R._active_server_bin(c)
        ok, error = router_ctl.restart(
            sbin, config.ini_path(), c["router_port"],
            mutation.router_host, mutation.router_api_key, R.LOGDIR,
            c.get("router_local_key", ""), R._router_pool(c, sbin),
            slot_save=R._el_slot_save(c))
    except Exception as exc:
        ok, error = False, exc
    running = router_ctl.is_running(c["router_port"])
    out = _network_status(c, running)
    out.update({
        "ok": bool(ok),
        "saved": True,
        "restart_status": ("failed" if not ok else
                           "running" if running else "starting"),
    })
    if error:
        out["error"] = _network_error(error, mutation.router_api_key)
    if mutation.generated_api_key is not None:
        out["generated_api_key"] = mutation.generated_api_key
    return (200 if ok else 500), out
