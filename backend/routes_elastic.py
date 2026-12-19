"""Elastic VRAM: elastic.py plans, slotkeep.py keeps the conversation.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import config, elastic, footprint, gguf, os, osplat, slotkeep, threading

import routes as R


def _el_slot_save(c):
    """Whether the router gets a slot save folder: only while Elastic VRAM is
    on and keeps conversations. Read when the router (re)starts; toggling
    either never restarts it (that would unload the model being kept)."""
    return bool(c.get("elastic_vram") and c.get("elastic_keep_conversation", True))


def _el_layout(path):
    """gguf.layout(path), read again only when the file changes: a tick comes
    every 5 s and a big model has thousands of tensors."""
    try:
        mtime = os.path.getmtime(path)
    except (OSError, TypeError, ValueError):
        return None
    got = R._EL_LAYOUTS.get(path)
    if not got or got[0] != mtime:
        got = R._EL_LAYOUTS[path] = (mtime, gguf.layout(path))
    return got[1]


def _el_placed(c=None):
    p = (c or R.cfg()).get("elastic_placed")
    return p if isinstance(p, dict) else {}


def _el_record(mid, rec):
    def fn(c):
        p = c.get("elastic_placed") if isinstance(c.get("elastic_placed"), dict) else {}
        if rec:
            p[mid] = rec
        else:
            p.pop(mid, None)
        c["elastic_placed"] = p
    config.mutate(fn)


def _el_ini():
    """Elastic only resizes llama.cpp router models, so it reads and writes the
    llama.cpp models.ini whichever engine is active."""
    return config.ini_path("llamacpp")


def _el_llamacpp(c=None):
    return (c or R.cfg()).get("active_engine", "llamacpp") == "llamacpp"


def _el_pending(old, new):
    """The record to hold while models.ini is rewritten: `old`, plus the keys
    `new` adds that `old` doesn't have. Every key then matches the ini whether
    the write lands or not: a key `old` has keeps its on-disk value until the
    write succeeds, and an added key that never got written reads as a user
    edit to plan_keys, which leaves the user's value alone."""
    old, new = old or {}, new or {}
    keys, was = dict(old.get("keys") or {}), dict(old.get("was") or {})
    for k, v in (new.get("keys") or {}).items():
        if k not in keys:
            keys[k] = v
            was[k] = (new.get("was") or {}).get(k)
    return _el_with_room({"keys": keys, "was": was}, old.get("room")) if keys else None


def _el_with_room(rec, room):
    """rec plus the free MiB per GPU the model had at the user's own settings
    before its first shrink (the controller grows back to that). It lives
    under the record's "room", which plan_keys never reads as an ini key, so
    it goes exactly when the record goes: back at the top, give-up, tidy."""
    if rec and room:
        rec["room"] = {str(g): int(v) for g, v in room.items()}
    return rec


def _el_room(rec):
    """A record's room with the GPU ids the snapshot uses (JSON made them
    strings), or None."""
    room = (rec or {}).get("room")
    if not isinstance(room, dict) or not room:
        return None
    try:
        return {int(g) if str(g).isdigit() else g: int(v) for g, v in room.items()}
    except (TypeError, ValueError):
        return None


def _el_spelt(section, keys):
    """A step's keys (canonical names) under the spelling `section` already
    uses - what plan_keys writes - so the settings we predict and key
    footprints by are the ones the load will actually read."""
    _, rec = elastic.plan_keys(section or {}, None, keys)
    return (rec or {}).get("keys") or {}


def _el_user_settings(mid, secs, rec):
    """mid's effective settings as the user wrote them: our keys taken back out."""
    sec = dict(secs.get(mid) or {})
    for k, v in ((rec or {}).get("keys") or {}).items():
        if sec.get(k) == v:
            w = (rec.get("was") or {}).get(k)
            if w is None:
                sec.pop(k, None)
            else:
                sec[k] = str(w).split(";", 1)[0].strip()
    return {**(secs.get("*") or {}), **sec}


def _el_step_settings(mid, secs, rec, keys):
    """mid's effective settings at a step with `keys`."""
    return {**_el_user_settings(mid, secs, rec), **_el_spelt(secs.get(mid), keys)}


def _el_gpus():
    """{gpu: {"used", "total"}} in MiB, straight from nvidia-smi."""
    if osplat.IS_MAC:                 # unified memory: nothing to move layers to
        return {}
    return {g["index"]: {"used": g["used"], "total": g["total"]}
            for g in R._gpu_telemetry()
            if "index" in g and "used" in g and "total" in g and "via" not in g}


def _el_snapshot():
    """The controller's look, every 5 s: nothing (no nvidia-smi run) while
    Elastic is off and nothing of ours is left to put back."""
    c = R.cfg()
    if not c.get("elastic_vram") and not _el_placed(c):
        return {}
    return R._el_gpus()


def _el_measured(m, gpus):
    """One footprint out of Store.measured()'s {devices: {gpu: MiB}}: the one
    for the GPUs we see, else the largest."""
    if not m:
        return None
    return m.get(tuple(sorted(gpus))) or max(m.values(), key=lambda fp: sum(fp.values()))


def _el_models(gpus):
    """The loaded router models Elastic may resize, each with its ladder, every
    step's footprint (measured when a load has measured it) and the step it's
    on now. Models on a build of their own and vLLM are out of scope."""
    c = R.cfg()
    placed = _el_placed(c)
    if not c.get("elastic_vram") and not placed:
        return []
    if not _el_llamacpp(c):
        return []
    secs = config.read_sections(_el_ini())
    build = R.SLOTS.build_id(R._active_server_bin(c))
    out = []
    for mid in R._router_loaded_ids(("loaded", "sleeping")):   # not one still loading
        if R.PROCS.has(mid) or mid not in secs:
            continue
        rec = placed.get(mid)
        user = _el_user_settings(mid, secs, rec)
        lay = R._el_layout(user.get("model") or "")
        steps = elastic.ladder(user, lay)
        if not steps:
            continue
        measured, predicted = [], []
        for st in steps:
            s = _el_step_settings(mid, secs, rec, st["keys"])
            measured.append(_el_measured(R.SLOTS.store.measured(footprint.key(mid, build, s)), gpus))
            predicted.append(int(footprint.predict(s, lay)["need_mib"]))
        out.append({"id": mid, "steps": steps, "at": _el_at(secs.get(mid) or {}, rec, steps),
                    "fps": elastic.footprints(measured, predicted, gpus), "room": _el_room(rec)})
    return out


def _el_at(section, rec, steps):
    """The step a model is on. Only our keys still in effect count (one the
    user has since edited is theirs). None: at the top. Rec keys carry the
    section's spelling (gpu-layers), ladder keys are canonical (n-gpu-layers),
    so both are compared normalized. Keys of ours that match no step (the
    ladder moved: a new build, an edited [*]) mean resized to somewhere
    unknown: call it the smallest step, which the controller can only grow
    from, so a grow, or turning Elastic off, takes it back to the top."""
    ours = footprint._norm({k: v for k, v in ((rec or {}).get("keys") or {}).items()
                            if section.get(k) == v})
    if not ours:
        return 0
    return next((i for i, st in enumerate(steps) if footprint._norm(st["keys"]) == ours),
                len(steps) - 1)


def _el_kv_mib(mid):
    secs = config.read_sections(_el_ini())
    s = {**(secs.get("*") or {}), **(secs.get(mid) or {})}
    p = footprint.predict(s, R._el_layout(s.get("model") or ""))
    return int(p.get("kv_gpu_mib", 0) + p.get("kv_ram_mib", 0))


def _el_save(mid):
    notes = [] if slotkeep.wait_idle(R.router, mid) else ["a reply in progress was cut off"]
    files, why = slotkeep.save(R.router, mid, R.ELASTIC_DIR, _el_kv_mib(mid))
    if why:
        notes.append(why)
    return {"files": files, "note": "; ".join(notes)}


def _el_swap(mid, step, room=None):
    """Move mid to `step`: write the keys (recorded so they can be put back; a
    user edit wins, along with `room`, else the room already recorded), reload
    the preset, load. "" on success, else why not. On
    a single-model router, measure the step's footprint around the load - the
    pool's slot manager records its own.

    Record and models.ini are kept in step as far as two files can be: the
    write is one atomic file replace, bracketed by _el_pending (before) and
    the new record (after). A write that fails puts the old record back; a
    record that fails after the write puts the ini's old values back, best
    effort. A key can only leak if that rollback fails too. The unload and
    reload come after, so they can't strand a key."""
    if not _el_llamacpp():
        return "Elastic VRAM only resizes llama.cpp router models"
    ini = _el_ini()
    old = _el_placed().get(mid)
    sec = config.read_sections(ini, raw=True).get(mid) or {}
    writes, rec = elastic.plan_keys(sec, old, step["keys"])
    rec = _el_with_room(rec, room or (old or {}).get("room"))
    if writes:
        R._el_record(mid, _el_pending(old, rec))
        try:
            config.set_keys(mid, writes, path=ini)
        except Exception:
            R._el_record(mid, old)
            raise
    try:
        R._el_record(mid, rec)
    except Exception:
        if writes:                                # the pending record still covers
            try:                                  # the old values: put them back
                config.set_keys(mid, {k: sec.get(k) for k in writes}, path=ini)
            except Exception:
                pass
        raise
    R._reload_preset(mid)                           # unloads first when it's running
    pool = R._slots_on()
    before = None if pool else R._el_gpus()         # not the gated look: a grow to the
    try:                                          # top has just cleared the record
        R._load_and_wait(mid, "main" if R.SLOTS._main() == mid else "worker")
    except RuntimeError as e:
        return str(e) or "load failed"
    if before:
        _el_measure(mid, rec, step, before, R._el_gpus())
    return ""


def _el_measure(mid, rec, step, before, after):
    """Record what the load of `step` took on each GPU - unless it's far from
    the prediction (half to one and a half times it), which means other apps
    grew or shrank during the load and the delta isn't the model's."""
    fp = {g: after[g]["used"] - before[g]["used"] for g in after if g in before}
    devices = sorted(g for g, v in fp.items() if v >= footprint.NOISE_MIB)
    s = _el_step_settings(mid, config.read_sections(_el_ini()), rec, step["keys"])
    lay = R._el_layout(s.get("model") or "")
    if lay:
        need = int(footprint.predict(s, lay).get("need_mib") or 0)
        took = sum(fp[g] for g in devices)
        if need > 0 and not need * 0.5 <= took <= need * 1.5:
            return
    R.SLOTS.store.record(footprint.key(mid, R.SLOTS.build_id(R._active_server_bin()), s),
                       devices, fp)


def _el_restore(mid, handle):
    try:
        return slotkeep.restore(R.router, mid, handle["files"])
    finally:
        slotkeep.drop(R.ELASTIC_DIR, handle["files"])


def _el_drop(handle):
    slotkeep.drop(R.ELASTIC_DIR, (handle or {}).get("files") or [])


def _el_giveup(mid):
    """Even the smallest step didn't load: the user's keys go back and the
    model stays unloaded until they load it. The record goes only once the
    keys are back, so a failed write leaves it for tidy(). On another engine
    nothing is touched: tidy() puts the keys back once llama.cpp is active."""
    if not _el_llamacpp():
        return
    ini = _el_ini()
    writes, _ = elastic.plan_keys(config.read_sections(ini, raw=True).get(mid) or {},
                                  _el_placed().get(mid), {})
    if writes:
        config.set_keys(mid, writes, path=ini)
    R._el_record(mid, None)
    R._reload_preset(mid)


def _el_tidy():
    """A resized model that's no longer loaded (unloaded by hand, by Game
    mode, by a router restart) gets the user's keys back. Each model's keys go
    in one models.ini write, and its record goes only after that write, so a
    failure partway leaves the rest recorded for the next tick; whatever was
    written still reaches the router. On another engine the llama.cpp router
    isn't the one answering: the records wait until it's back."""
    c = R.cfg()
    placed = _el_placed(c)
    if not placed or not _el_llamacpp(c):
        return
    st, data = R.router("/models")          # never raises: 599 when it's down
    if st != 200 or not isinstance(data, dict):
        return
    up = {m.get("id") for m in data.get("data", [])
          if (m.get("status") or {}).get("value") in ("loaded", "loading", "sleeping")}
    gone = [mid for mid in placed if mid not in up]
    if not gone:
        return
    ini = _el_ini()
    raw = config.read_sections(ini, raw=True)
    wrote = False
    try:
        for mid in gone:
            writes, _ = elastic.plan_keys(raw.get(mid) or {}, placed[mid], {})
            if writes:
                config.set_keys(mid, writes, path=ini)
                wrote = True
            R._el_record(mid, None)
    finally:
        if wrote:
            R.reload_presets()


def get_elastic(req):
    return 200, R.ELASTIC.status()


def post_elastic_grow(req):
    """Grow a resized model back now. The swap takes seconds (a 27B about 20),
    so it runs in the background; the event log says how it went."""
    mid = str(req.body.get("model") or "")
    st = R.ELASTIC.status()
    if mid and st.get("swapping") == mid:
        return 409, {"ok": False, "error": f"{mid} is being resized right now"}
    if not any(m["id"] == mid and m["at"] > 0 for m in st["models"]):
        return 400, {"ok": False, "error": f"{mid or 'that model'} isn't resized"}
    threading.Thread(target=R.ELASTIC.safe_grow, args=(mid,), daemon=True,
                     name="elastic-grow").start()
    return 200, {"ok": True}
