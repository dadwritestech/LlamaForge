"""Presets, profiles, recipes and auto-tune.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import config, gallery, hub, os, prebuilt, profiles, recipes, time

import routes as R


def get_presets(req):
    return 200, {"presets": config.get_presets()}


def post_autotune_recommend(req):
    return 200, R._autotune_recommend(req.body)


def post_autotune_refine(req):
    return 200, R._autotune_refine(req.body)


def post_presets_save(req):
    name = (req.body.get("name", "") or "").strip()
    try:
        presets = config.save_preset(name, req.body.get("settings", {}))
    except ValueError as e:
        raise R.ApiError(400, str(e))
    # Re-sync every model bound to this preset: editing "coding" once updates
    # all models using it - the point of binding (issue #2).
    clean = R._clean_settings(presets.get(name, {}))
    for engine in config.PRESET_ENGINES:
        for mid in config.bindings_for_preset(name, engine):
            R._reconcile_preset_binding(mid, clean, engine)
    return 200, {"ok": True, "presets": presets}


def post_presets_delete(req):
    name = req.body.get("name", "")
    if name in config.get_presets():
        for engine in config.PRESET_ENGINES:
            for mid in config.bindings_for_preset(name, engine):
                R._reconcile_preset_binding(mid, {}, engine)
    return 200, {"ok": config.delete_preset(name)}


def post_presets_bind(req):
    """Bind a preset as a model's default (name="" unbinds). Binding
    materializes only absent knobs; unbinding removes only unchanged values
    that LlamaForge previously materialized."""
    mid = (req.body.get("model", "") or "").strip()
    name = (req.body.get("name", "") or "").strip()
    engine = R.cfg().get("active_engine", "llamacpp")
    if not mid:
        raise R.ApiError(400, "model id is required")
    try:
        if name:
            preset = config.get_presets().get(name)
            if preset is None:
                raise ValueError(f"unknown preset: {name}")
            R._reconcile_preset_binding(mid, preset, engine)
        else:
            R._reconcile_preset_binding(mid, {}, engine)
        binds = config.bind_preset(mid, name, engine)
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"ok": True, "bindings": binds}


def post_presets_apply(req):
    mid = req.body.get("model", "")
    name = req.body.get("name", "")
    preset = config.get_presets().get(name)
    if preset is None:
        raise R.ApiError(400, f"unknown preset: {name}")
    # apply exactly like /api/save so a loaded model reloads with the knobs
    clean = R._clean_settings(preset)
    applied = list(clean)
    # the preset's spelling replaces the section's other-polarity one, as a
    # save from the editor does
    for key, others in R._contrary_spellings(k for k, v in clean.items() if v is not None).items():
        for a in others:
            clean.setdefault(a, None)
    running = R._apply_knobs_and_reload(mid, clean)
    return 200, {"ok": True, "applied": applied, "was_running": running}


def post_profiles_save(req):
    try:
        profs = config.save_profile(req.body.get("name", ""), req.body.get("profile"))
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"ok": True, "profiles": profs}


def post_profiles_delete(req):
    return 200, {"ok": config.delete_profile(req.body.get("name", ""))}


def _wait_router(timeout=90):
    """After a restart the router takes a moment to bind; loads sent before
    that fail with connection refused."""
    end = time.time() + timeout
    while time.time() < end:
        if R.router("/models", timeout=5)[0] == 200:
            return True
        time.sleep(1)
    return False


def post_profiles_launch(req):
    """Switch to the profile's engine build if it pins one, apply its preset,
    then load its model. Each step reports which one failed."""
    name = req.body.get("name", "")
    prof = config.get_profiles().get(name)
    if prof is None:
        raise R.ApiError(404, f"unknown profile: {name}")
    try:
        p = profiles.plan(prof, prebuilt.list_installs(R.ENGINES_DIR, R.cfg().get("server_bin", "")),
                          config.get_presets())
    except ValueError as e:
        return 200, {"ok": False, "step": "plan", "error": str(e)}
    if prof.get("source") == "recipe" and p["settings"] is not None:
        # its preset may have been edited since the import - same gate again
        try:
            p["settings"] = recipes.clean(p["settings"], _recipe_knobs())[0]
        except R.ApiError as e:
            return 200, {"ok": False, "step": "plan", "error": e.message}
    if p["switch_bin"]:
        ok, err = R._activate_prebuilt(p["switch_bin"])
        if not ok:
            return 200, {"ok": False, "step": "engine", "error": err}
        if not R._wait_router():
            return 200, {"ok": False, "step": "engine",
                         "error": "the router didn't come back on the pinned build - see the router log"}
    if p["settings"] is not None:
        R._apply_knobs_and_reload(p["model"], p["settings"])
    ok, err = R.REGISTRY.for_model(p["model"], p["backend"]).load(p["model"])
    return 200, {"ok": ok, "step": "load", "error": err,
                 "switched_engine": bool(p["switch_bin"]), "model": p["model"]}


def post_profiles_export(req):
    """A saved profile as a shareable recipe (see recipes.py)."""
    name = req.body.get("name", "")
    prof = config.get_profiles().get(name)
    if prof is None:
        raise R.ApiError(404, f"unknown profile: {name}")
    sections = config.read_sections()
    section = sections.get(prof["model"])
    if section is None:
        raise R.ApiError(400, f"{prof['model']} is no longer in models.ini")
    # what actually runs: the [*] defaults under the model's own section
    section = {**sections.get("*", {}), **section}
    try:
        recipe = recipes.export(name, prof, section, config.get_presets(),
                                prebuilt.list_installs(R.ENGINES_DIR, R.cfg().get("server_bin", "")),
                                R._known_knobs())
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"ok": True, "recipe": recipe}


def get_recipes_gallery(req):
    """Community recipes (recipes/ in the repo), live from GitHub or bundled."""
    files, source = gallery.files(os.path.join(R.ROOT, "recipes"), force=req.flag("force"))
    return 200, {"source": source,
                 "recipes": gallery.entries(files, config.read_sections(), R._known_knobs())}


def _known_knobs():
    """recipes.knob_index of the live schema, or None when there is none
    (router binary missing): then only canonical allowlisted names pass."""
    try:
        return recipes.knob_index(R.schema()) or None
    except Exception:
        return None


def _recipe_knobs():
    """The schema a recipe must be checked against before it touches this
    machine; without one an alias can't be told from an unknown flag."""
    known = R._known_knobs()
    if known is None:
        raise R.ApiError(409, "recipes need the llama-server knob list - "
                            "set up a llama.cpp build first (Build / Update)")
    return known


def _start_recipe_download(model):
    """Fetch the recipe's GGUF (all shards) from its repo through the normal
    download manager; the UI imports again once it finishes."""
    if not model["hf_repo"]:
        return "this model isn't on this machine and the recipe doesn't say where it came from"
    try:
        listing = hub.files(model["hf_repo"])
    except Exception as e:
        return f"couldn't list {model['hf_repo']} on Hugging Face: {e}"
    want = model["file"].lower()
    f = next((f for f in listing.get("files", [])
              if os.path.basename(f["path"]).lower() == want), None)
    if f is None:
        return f"{model['file']} isn't in {model['hf_repo']} any more"
    paths = hub.shard_paths(f["path"], f.get("shards", 1))
    if f.get("mtp"):
        paths.append(f["mtp"])
    dest = os.path.join(R.download_dir(), model["hf_repo"].replace("/", "--"))
    if not R.DOWNLOADS.start(model["hf_repo"], paths, dest):
        return "another download is running - try again when it finishes"
    return ""


def post_profiles_import(req):
    """Turn a recipe into a preset + profile on this machine. When its model
    isn't here, {missing} (and with download=true, start fetching it)."""
    try:
        r = recipes.parse(req.body.get("recipe"), _recipe_knobs())
    except ValueError as e:
        raise R.ApiError(400, str(e))
    local = recipes.match_local(r["model"], config.read_sections())
    if not local:
        out = {"ok": False, "missing": r["model"], "dropped": r["dropped"]}
        if req.body.get("download"):
            err = _start_recipe_download(r["model"])
            out.update(downloading=not err, error=err)
        return 200, out
    preset = ""
    if r["settings"]:
        preset = recipes.unique_name(r["name"], config.get_presets())
        config.save_preset(preset, r["settings"])
    engine = recipes.match_engine(r["engine"], prebuilt.list_installs(R.ENGINES_DIR, R.cfg().get("server_bin", "")))
    name = recipes.unique_name(r["name"], config.get_profiles())
    config.save_profile(name, {"model": local, "backend": "llamacpp", "preset": preset, "engine": engine,
                               "source": "recipe"})
    wanted = r["engine"] and not engine
    return 200, {"ok": True, "name": name, "model": local, "preset": preset, "engine": engine,
                 "engine_missing": f"{r['engine']['tag']} {r['engine']['variant']}".strip() if wanted else "",
                 "dropped": r["dropped"]}
