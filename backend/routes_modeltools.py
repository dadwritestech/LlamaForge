"""Per-model tools: X-ray, metadata, diagnosis, templates, samplers, re-upload, reclaim, scan.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import builds, compat, config, diag, footprint, gguf, hub, os, re, reclaim, reupload, samplers, scanner, time, tmpldoctor, xray

import routes as R


def get_template_check(req):
    """Template doctor: the model's embedded chat template against its repo's
    current file and its base model (network, a few seconds)."""
    mid = req.q("model")
    sect = config.read_sections().get(mid) if mid and mid != "*" else None
    if not sect or not sect.get("model"):
        raise R.ApiError(404, "unknown model")
    out = tmpldoctor.check(sect["model"])
    out["override"] = sect.get("chat-template-file") or None
    return 200, out


def post_template_apply(req):
    """source 'repo' or 'base': save that template (from the last check) and
    point --chat-template-file at it. '' removes the override."""
    mid, source = req.body.get("model"), req.body.get("source") or ""
    sect = config.read_sections().get(mid) if isinstance(mid, str) and mid != "*" else None
    if not sect or not sect.get("model"):
        return 200, {"ok": False, "error": "unknown model"}
    if source not in ("", "repo", "base"):
        return 200, {"ok": False, "error": "source must be repo or base"}
    try:
        dest = tmpldoctor.save(mid, sect["model"], source) if source else None
    except (ValueError, OSError) as e:
        return 200, {"ok": False, "error": str(e)}
    config.set_keys(mid, {"chat-template-file": dest})
    return 200, {"ok": True, "file": dest, "was_running": R._reload_preset(mid)}


def get_samplers(req):
    """The samplers the model's makers publish (generation_config.json), next
    to what models.ini sets now. `inherited` = knobs only [*] sets."""
    mid = req.q("model")
    secs = config.read_sections()
    sect = secs.get(mid) if mid and mid != "*" else None
    if not sect or not sect.get("model"):
        raise R.ApiError(404, "unknown model")
    out = samplers.recommend(sect["model"])
    glob = secs.get("*", {})
    out["current"] = {k: sect.get(k, glob.get(k)) for k in samplers.KNOBS if k in sect or k in glob}
    out["inherited"] = [k for k in samplers.KNOBS if k not in sect and k in glob]
    return 200, out


def _model_files():
    return {m: s["model"] for m, s in config.read_sections().items() if m != "*" and s.get("model")}


def get_reupload(req):
    """Re-upload watch: ?refresh=1 checks every model's HF repo now; otherwise
    the cached answer (`stale` says it's over a day old)."""
    files = _model_files()
    out = reupload.scan(files) if req.q("refresh") else reupload.cached(files)
    out["stale"] = reupload.stale(out)
    return 200, out


def post_reupload_fetch(req):
    """Re-download a re-uploaded model over the old file (all its shards).
    Unloads it first: Windows can't replace a mapped file."""
    mid = req.body.get("model")
    files = _model_files()
    r = reupload.cached(files)["models"].get(mid) if isinstance(mid, str) else None
    if not r or r.get("verdict") not in ("reuploaded", "changed"):
        return 200, {"ok": False, "error": "check for re-uploads first"}
    if r.get("hf_cache"):
        return 200, {"ok": False, "error": "this file is in the Hugging Face cache: update it with `hf download " + r["repo"] + "`"}
    path = r["path"]
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    paths = hub.shard_paths(path, int(m.group(2))) if m else [path]
    was = R._reload_preset(mid)
    if not R.DOWNLOADS.start(r["repo"], paths, os.path.dirname(files[mid]), overwrite=True):
        return 200, {"ok": False, "error": "another download is running"}
    return 200, {"ok": True, "was_running": was}


def get_reclaim(req):
    """Disk reclaim (reclaim.py): models unused for ?days= (90) and duplicate files."""
    try:
        days = max(1, min(3650, int(req.q("days", "90") or 90)))
    except (TypeError, ValueError):
        days = 90
    used, since = R._last_used()
    return 200, reclaim.report(config.read_sections(), used, since, time.time(), days)


def post_reclaim_delete(req):
    """Delete one registered model's GGUF file(s) and its models.ini section.
    The UI asks first; this refuses anything that isn't a plain registered .gguf."""
    mid = (req.body or {}).get("id") or ""
    sections = config.read_sections()
    try:
        reclaim.check(mid, sections)        # refuse before unloading anything
    except ValueError as e:
        return 200, {"ok": False, "error": str(e)}
    st, data = R.router("/models")
    loaded = any(m.get("id") == mid and (m.get("status") or {}).get("value") in ("loaded", "sleeping", "loading")
                 for m in data.get("data", [])) if st == 200 else False
    if loaded:
        R.router("/models/unload", "POST", {"model": mid})
    try:
        freed = reclaim.delete_model(mid, sections)
    except (ValueError, OSError) as e:
        return 200, {"ok": False, "error": str(e)}
    engine = R.cfg().get("active_engine", "llamacpp")
    config.remove_section(mid)
    R._reconcile_preset_binding(mid, {}, engine)
    config.prune_binding(mid, engine)
    config.prune_vision(mid, engine)
    R.reload_presets()
    return 200, {"ok": True, "freed": freed}


def get_scan_missing(req):
    ini = config.read_sections()
    st, data = R.router("/models")
    loaded = {m["id"] for m in data.get("data", [])
              if st == 200 and m.get("status", {}).get("value") == "loaded"}
    missing = [{"id": sec, "model": kv["model"], "loaded": sec in loaded}
               for sec, kv in ini.items()
               if sec != "*" and kv.get("model") and not os.path.exists(kv["model"])]
    return 200, {"missing": missing}


def get_model_metadata(req):
    """The editor's GGUF card: header facts, and which llama.cpp family can
    load the file (compat.py), read when a row opens, never on the poll."""
    mid = req.q("model")
    sect = config.read_sections().get(mid, {})
    mpath = sect.get("model")
    meta = gguf.metadata(mpath) if mpath else None
    c = R.cfg()
    pins = c.get("model_builds") if isinstance(c.get("model_builds"), dict) else {}
    opts = builds.options(c, R._installs(c))
    ok = compat.for_model(mpath) if mpath else dict(compat.UNKNOWN)
    # an ik older than the file crashes on it instead of refusing: ask its checkout
    ids = ok.get("ids") or []
    stale = compat.missing(ids, compat.build_types(c.get("ik_llama_src"))) if ids else []
    ok["advice"] = compat.advice(ok["class"], ok["types"], c.get("active_engine", "llamacpp"),
                                 build=pins.get(mid, ""),
                                 ik_built=any(o["ref"] == builds.IK for o in opts),
                                 ik_missing=stale)
    # a model family newer than the build: "unknown model architecture" at load
    ok["arch_advice"] = compat.arch_advice((meta or {}).get("architecture"),
                                           compat.build_archs(builds.source_dir(mid, c, R._installs(c))))
    return 200, {"metadata": meta or {}, "compat": ok,
                 "builds": {"options": [{k: o[k] for k in ("ref", "label", "router")} for o in opts],
                            "pinned": pins.get(mid, "")}}


def _xray_fit_query(req):
    """(ctx, kv) from ?ctx=N&kv=TYPE: Fit my VRAM's context and KV cache type,
    None when not asked."""
    ctx, kv = req.q("ctx"), req.q("kv")
    if ctx != "" and not re.fullmatch(r"\d{3,7}", str(ctx)):
        raise R.ApiError(400, "ctx must be a context length in tokens")
    if kv != "" and str(kv).lower() not in footprint._KV_BYTES:
        raise R.ApiError(400, "kv must be a KV cache type, like f16 or q8_0")
    return (int(ctx) if ctx != "" else None), (str(kv).lower() if kv != "" else None)


def _xray_fit(lay, s, info, vram):
    """The fit block an X-ray returns: the context and cache types it was judged
    at, the usable VRAM, and the whole need and KV cache of the view on screen
    (bytes), by footprint.predict(), the "Can I run it?" pages' rule."""
    p = footprint.predict(s, lay)
    return {**info, "usable": xray.usable_mib(vram) * xray.M,
            "need": p["need_mib"] * xray.M, "kv": p["kv_gpu_mib"] * xray.M}


def get_model_xray(req):
    """The model taken apart (xray.py) under its own settings; ?ngl=N asks
    "what if" without touching models.ini, ?ctx=N&kv=TYPE what Fit my VRAM judges at."""
    mid = req.q("model")
    secs = config.read_sections()
    if not mid or mid == "*" or mid not in secs:
        raise R.ApiError(404, "no such model")
    own = s = {**(secs.get("*") or {}), **secs[mid]}
    ngl, ncmoe = req.q("ngl"), req.q("ncmoe")
    if ngl != "":
        if not re.fullmatch(r"\d{1,4}", str(ngl)):
            raise R.ApiError(400, "ngl must be a whole number of layers")
        s = xray.with_ngl(s, ngl)
    if ncmoe != "":
        if not re.fullmatch(r"\d{1,4}", str(ncmoe)):
            raise R.ApiError(400, "ncmoe must be a whole number of blocks")
        s = xray.with_ncmoe(s, int(ncmoe))
    ctx, kv = _xray_fit_query(req)
    lay = R._el_layout(s.get("model") or "")
    v = xray.view(lay, s)
    if v is None:
        raise R.ApiError(422, "couldn't read this model's GGUF header")
    fs, info = xray.fit_settings(own, lay, ctx=ctx, kv=kv)
    s = {**s, **{key: fs[key] for key in xray._FIT_KEYS}}
    v["model"] = mid
    v["configured_ngl"] = footprint.placer(own, lay)[1]["n_gpu"]
    experts = xray.has_experts(lay)
    k = xray.ncmoe_of(s, v["n_layer"]) if experts else 0
    vram = R.total_vram_mib() * 1024 * 1024
    v.update(experts=experts, ncmoe=k, configured_ncmoe=xray.ncmoe_of(own, v["n_layer"]) if experts else 0,
             flags=xray.flags(v["ngl"], k, info), vram=vram, fit=_xray_fit(lay, s, info, vram),
             best=xray.placement(lay, xray.usable_mib(vram), fs) if vram else None)
    repo, rel = tmpldoctor.repo_path(s.get("model") or "")
    v["file"] = rel.rsplit("/", 1)[-1] if rel else os.path.basename(s.get("model") or "")
    vs = req.q("vs")
    if vs:
        # another quant of the same repo, read by header Range: it must be one
        # the repo lists, so this never fetches an arbitrary URL
        pick = next((f for f in _xray_quants(repo) if f["path"] == vs), None) if repo else None
        if pick is None or ".." in vs:
            raise R.ApiError(400, "pick a file from this model's Hugging Face repo")
        other = xray.view(xray.remote_layout(repo, vs, shards=pick["shards"]), s)
        if other is None:
            raise R.ApiError(502, f"couldn't read the header of {vs} from Hugging Face")
        other["file"] = vs
        v["vs"] = other
    return 200, v


def post_model_xray_apply(req):
    """Keep an X-ray placement: write n-gpu-layers / n-cpu-moe into the model's
    models.ini section (other spellings of them dropped), then reload it like Save."""
    b = req.body
    mid = b.get("model")
    secs = config.read_sections()
    if not mid or mid == "*" or mid not in secs:
        raise R.ApiError(404, "no such model")

    def count(key, what):
        val = b.get(key, 0 if key == "ncmoe" else None)
        if isinstance(val, bool) or not re.fullmatch(r"\d{1,4}", str(val)):
            raise R.ApiError(400, f"{key} must be a whole number of {what}")
        return int(val)
    n, k = count("ngl", "layers"), count("ncmoe", "blocks")
    ctx, kv = b.get("ctx"), b.get("kv")
    if ctx is not None and (isinstance(ctx, bool) or not re.fullmatch(r"\d{3,7}", str(ctx))):
        raise R.ApiError(400, "ctx must be a context length in tokens")
    if kv is not None and str(kv).lower() not in footprint._KV_BYTES:
        raise R.ApiError(400, "kv must be a KV cache type, like f16 or q8_0")
    keys = ("n-gpu-layers", "n-cpu-moe", "cpu-moe")
    keys += ("ctx-size",) if ctx is not None else ()
    keys += ("cache-type-k", "cache-type-v") if kv is not None else ()
    drop = {key: None for key in secs[mid]
            if footprint._ALIASES.get(key.strip().lower(), key.strip().lower()) in keys}
    knobs = {**drop, "n-gpu-layers": str(n), "n-cpu-moe": str(k) if k else None}
    info = None
    if ctx is not None:
        knobs["ctx-size"] = str(int(ctx))
    if kv is not None:
        kv = str(kv).lower()
        # f16 is llama-server's own default: leave no line for it
        knobs.update({"cache-type-k": kv if kv != "f16" else None, "cache-type-v": kv if kv != "f16" else None})
    if ctx is not None:     # the cache types it keeps when none was picked
        info = xray.fit_settings({**(secs.get("*") or {}), **secs[mid]}, None, ctx=int(ctx), kv=kv)[1]
    was = R._apply_knobs_and_reload(mid, knobs)
    return 200, {"ok": True, "flags": xray.flags(n, k, info), "was_running": was}


def _xray_quants(repo):
    try:
        return xray.quants(repo)
    except (OSError, ValueError, KeyError):
        return []


def get_model_xray_quants(req):
    """The other quants of this model's Hugging Face repo, to X-ray side by side."""
    mid = req.q("model")
    secs = config.read_sections()
    if not mid or mid == "*" or mid not in secs:
        raise R.ApiError(404, "no such model")
    path = {**(secs.get("*") or {}), **secs[mid]}.get("model") or ""
    repo, rel = tmpldoctor.repo_path(path)
    if not repo:
        return 200, {"repo": "", "current": "", "files": [],
                     "reason": "This file wasn't downloaded from Hugging Face, so there's no repo to compare against."}
    try:
        files = xray.quants(repo)
    except (OSError, ValueError, KeyError):
        return 200, {"repo": repo, "current": rel, "files": [],
                     "reason": "Couldn't reach Hugging Face to list this repo's files."}
    return 200, {"repo": repo, "current": rel, "files": files, "reason": ""}


def get_hub_xray(req):
    """X-ray a Hugging Face file you don't have yet, from its header alone.
    Starts at the placement that keeps the most weight on the GPU within your
    VRAM (-ngl, or for a MoE all layers with --n-cpu-moe); ?ngl=N, ?ncmoe=K, ?vs=path,
    ?ctx=N&kv=TYPE (the context and KV cache type the fit is judged at)."""
    repo, path, vs, ngl = req.q("repo"), req.q("path"), req.q("vs"), req.q("ngl")
    ncmoe = req.q("ncmoe")
    if not R._HF_REPO.fullmatch(repo or "") or ".." in repo:
        raise R.ApiError(400, "repo must look like owner/name")
    if ngl != "" and not re.fullmatch(r"\d{1,4}", str(ngl)):
        raise R.ApiError(400, "ngl must be a whole number of layers")
    if ncmoe != "" and not re.fullmatch(r"\d{1,4}", str(ncmoe)):
        raise R.ApiError(400, "ncmoe must be a whole number of blocks")
    ctx, kv = _xray_fit_query(req)
    try:
        files = xray.quants(repo)
    except (OSError, ValueError, KeyError):
        raise R.ApiError(502, "couldn't list that repo's files on Hugging Face")
    # only files the repo lists, so this never fetches an arbitrary URL
    picks = {f["path"]: f for f in files}
    for p in (path, vs):
        if p and (p not in picks or ".." in p):
            raise R.ApiError(400, "pick a file from that Hugging Face repo")
    if not path:
        raise R.ApiError(400, "pick a file from that Hugging Face repo")

    def remote(p):
        lay = xray.remote_layout(repo, p, shards=picks[p]["shards"])
        if lay is None:
            raise R.ApiError(502, f"couldn't read the header of {p} from Hugging Face")
        return lay

    lay = remote(path)
    vram = R.total_vram_mib() * 1024 * 1024
    fs, info = xray.fit_settings({}, lay, ctx=ctx, kv=kv)
    best = (xray.placement(lay, xray.usable_mib(vram), fs) if vram
            else {"ngl": footprint.placer({}, lay)[1]["n_layer"] + 1, "ncmoe": 0})
    experts = xray.has_experts(lay)
    n = int(ngl) if ngl != "" else best["ngl"]
    k = (int(ncmoe) if ncmoe != "" else best["ncmoe"]) if experts else 0
    s = xray.with_ncmoe(xray.with_ngl(fs, n), k)
    v = xray.view(lay, s)
    if v is None:
        raise R.ApiError(502, f"couldn't read the header of {path} from Hugging Face")
    v.update(repo=repo, file=path, vram=vram, fit=_xray_fit(lay, s, info, vram), configured_ngl=best["ngl"],
             configured_ncmoe=best["ncmoe"], experts=experts, ncmoe=k, flags=xray.flags(n, k, info))
    if vs:
        other = xray.view(remote(vs), s)
        if other is None:
            raise R.ApiError(502, f"couldn't read the header of {vs} from Hugging Face")
        other["file"] = vs
        v["vs"] = other
    return 200, v


def get_model_diag(req):
    mid = req.q("model")
    ini = config.read_sections()
    merged = dict(ini.get("*", {}))
    merged.update(ini.get(mid, {}))
    # A model in its own process logs to its own file; on the router a load
    # prints ~50 lines of args before the child says anything, so the tail
    # must reach back past the spawn line of the last attempt.
    log = R.PROCS.log_tail(mid, 800) if R.PROCS.has(mid) else R.router_log_tail(800)
    return 200, {"diag": diag.diagnose(log, merged, model=mid)}


def post_scan(req):
    roots = (req.body.get("roots") or None) if "roots" in req.body \
        else (R.cfg().get("model_dirs") or None)
    return 200, {"entries": scanner.scan(roots)}


def post_scan_apply(req):
    entries = req.body.get("entries", [])
    R._persist_scanned_entries(entries)
    config.apply_ctx_defaults()
    R.reload_presets()
    return 200, {"ok": True, "added": len(entries)}


def post_scan_prune(req):
    ids, removed = req.body.get("ids", []), []
    st, data = R.router("/models")
    loaded = {m["id"] for m in data.get("data", [])
              if st == 200 and m.get("status", {}).get("value") == "loaded"}
    for mid in ids:
        sect = config.read_sections().get(mid)
        if sect is None:
            continue
        mpath = sect.get("model")
        if mpath and os.path.exists(mpath):
            continue                     # file reappeared - don't remove
        if mid in loaded:
            R.router("/models/unload", "POST", {"model": mid})
        if config.remove_section(mid):
            removed.append(mid)
            engine = R.cfg().get("active_engine", "llamacpp")
            R._reconcile_preset_binding(mid, {}, engine)
            config.prune_binding(mid, engine)
            config.prune_vision(mid, engine)
    if removed:
        R.reload_presets()
    return 200, {"removed": removed}
