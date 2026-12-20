"""LlamaForge configuration + models.ini management.

All machine-specific paths live in config.json so the project is portable:
nothing is hardcoded. On a fresh machine, bootstrap writes config.json.
"""
import paths
import copy, json, os, re, threading

import atomicio, gguf, network_policy

ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG    = paths.data("config.json")
PRESET_ENGINES = ("llamacpp", "ikllama")

# The dashboard is a ThreadingHTTPServer with background workers (stats poller,
# build/download threads), and config.json is edited by load->mutate->save at
# many call sites. Without a lock those interleave and silently drop one side's
# change. RLock (not Lock) because update() below calls load() and save() while
# already holding it.
_LOCK = threading.RLock()

# Set when load() finds an unreadable config.json. The dashboard surfaces this
# instead of silently running on - and saving over - a corrupt file.
LOAD_ERROR = None

DEFAULTS = {
    "llama_src":   "",                       # git checkout of llama.cpp
    "build_dir":   "",                       # cmake build dir (usually <src>/build)
    "server_bin":  "",                       # path to llama-server(.exe)
    "models_ini":  paths.data("models.ini"),
    "model_dirs":  [],                       # directories to scan for GGUFs
    "router_port": 8080,
    "panel_port":  8090,
    "chat_port":   8091,                      # llama.cpp's chat UI, proxied on its own origin
    "phone_enabled": False,                   # phone remote: a token-guarded chat page on the LAN
    "phone_port":  8092,
    "phone_token": "",                        # set when the remote is first turned on; never sent to the panel's JS state
    "router_host": "127.0.0.1",               # 127.0.0.1 = local only, 0.0.0.0 = reachable on the LAN
    "router_api_key": "",                     # required by clients when router_host != 127.0.0.1
    "router_local_key": "",                   # LlamaForge's own router key when the user set none (never shown)
    "wsl_distro":  "",                        # WSL distro that runs vLLM ("" = auto-pick default)
    "vllm_port":   8081,                      # port vLLM serves on (WSL localhost-forwarded to Windows)
    "npu_port":    8082,                      # FastFlowLM (NPU engine) serves here, 127.0.0.1 only
    "cpu_port":    8083,                      # CPU engine (llama-server, -dev none) serves here, 127.0.0.1 only
    "flm_bin":     "",                        # path to flm; empty = look on PATH
    "cmake_flags": {},                       # persisted build flags (from hardware detect)
    "git_remote":  "https://github.com/ggml-org/llama.cpp",
    # ik_llama mirrors the llama.cpp path trio and, like it, ships empty: these
    # belong to bootstrap and this machine, not to the defaults every install
    # inherits. An unset ik_llama_server_bin simply leaves the engine disabled.
    "ik_llama_src":    "",                    # git checkout of ik_llama.cpp
    "ik_llama_build_dir": "",                 # cmake build dir (usually <src>/build)
    "ik_llama_server_bin": "",                # path to ik_llama's llama-server(.exe)
    "ik_llama_models_ini": "",                # its own models.ini ("" -> sibling of models_ini)
    "ik_llama_git_remote": "https://github.com/ikawrakow/ik_llama.cpp",
    "ik_llama_cmake_flags": {},               # separate build flags for ik_llama
    "active_engine": "llamacpp",              # which binary the router uses: llamacpp | ikllama
    "auto_load_model": "",                    # model id to load automatically on launch ("" = none)
    "parmanu_bin":   "",                       # parmanu `anu`: binary, .js launcher or package dir ("" = PATH)
    "pi_bin":        "",                       # pi coding agent: .js entry, package dir or binary ("" = PATH)
    "claude_bin":    "",                       # Claude Code CLI override ("" = PATH / usual install spots)
    "claude_recent_dirs": [],                  # folders recently opened with Claude Code, newest first
    "presets":     {},                       # named knob sets: {name: {knob: value}}
    "profiles":    {},                       # {name: {model, backend, preset, engine}}
    "preset_bindings": {},                    # {model_id: preset_name} auto-applied on bind/edit
    "vision_off":     {},                     # {engine: {model_id: mmproj path}} vision turned off
    "mtp_auto_owned": {},                     # {engine: {model_id: {key: value}}}
    "preset_binding_snapshots": {},           # {engine: {model_id: {knob: owned_value}}}
    "ui_mode":     "lite",                    # "lite" (curated knobs) or "advanced" (all ~220)
    "onboarded":   False,                     # first-run wizard shown once, then True
    "anthropic_default_model": "",           # fallback local model id for the Anthropic shim
    "anthropic_shim_enabled":  True,          # serve /v1/messages (Anthropic-compatible)
    "wiki_dir":      "",                       # context-doc directory ("" -> <ROOT>/wiki)
    "wiki_profiles": {},                       # {name: {"docs":[...], "description":str}}
    "wiki_active":   {},                       # {model_id: profile_name}
    "theme":         "",                       # "" = follow OS/localStorage; "light"|"dark"
    "cvd":           False,                     # colorblind-safe palette + non-color cues
    "skin":          "",                       # "" = default (stowage); "stowage"|"hearth"|"classic"
    "vram_bandwidths":      {},   # optional {vram_bw,ram_bw,disk_bw} GB/s overrides (empty = presets/defaults)
    "vram_predict_enabled": True, # compute vramwise placement/tok-s estimates (offline; Discover only on expand)
    "docs_dir":      "",                        # "" = <ROOT>/docs/content
    "embers_dir":    "",                        # "" = <ROOT>/embers (ember wikis + embers.db)
    "tts_dir":       "",                        # "" = <ROOT>/tts (speech model + voice clips)
    "tts_default_voice": "",                    # voice clip used when a request names none
    "embers_scheduler":   True,                 # run due ember jobs in the panel process
    "embers_swap_models": True,                 # embers may load their pinned model when the router is idle
    # Multi-model (slots.py): off = one model at a time, exactly as before.
    "multi_model":       False,                 # let the router hold several models at once
    "slot_cap":          3,                     # most models loaded together (2-4)
    "slot_headroom_mib": 1536,                  # per GPU, kept free beyond every plan
    "slot_autoload":     False,                 # let client requests load models (bypasses the planner)
    "game_mode":         False,                 # unload models while a game runs
    "router_watchdog":   True,                  # restart the router if it crashes
    "game_mode_keep":    [],                    # model ids game mode leaves loaded
    "game_mode_games":   [],                    # extra executables that count as games
    "game_mode_restore": True,                  # load them again when the game closes
    "elastic_vram":      False,                 # resize models when other apps need VRAM
    "elastic_grow":      True,                  # grow them back once it's free
    "elastic_keep_conversation": True,          # slot save/restore around a resize
    "elastic_headroom_mib": 1536,               # VRAM to keep free per GPU
    "elastic_placed":    {},                    # {model: {"keys", "was"}} - ours, reversible
    "slots":             {"main": "", "placed": {}},  # main model id; {model: keys LlamaForge wrote}
    # Per-model builds (builds.py): {model id: install dir name | "ik_llama"}.
    # A pin other than the router's own build runs the model in its own process.
    "model_builds":      {},
    "slot_port_base":    8100,                  # first port for those processes (slotproc)
    # Cloud-cost equivalent (prices.py). Private on purpose: none of these are in
    # network_policy.PUBLIC_CONFIG_KEYS or routes.CONFIG_WRITABLE; they are
    # written only by /api/prices/settings.
    "price_refresh":     False,                 # opt in to a weekly price-table check
    "price_checked_at":  0,                     # epoch of the last refresh attempt
    "price_headline":    "",                    # model id pinned for the headline ("" = cheapest flagship)
    "price_baselines":   {},                    # {vendor: model_id} - show only that model for the vendor
    "price_hidden":      [],                    # vendors with no chip
    "payback":           {},                    # {paid: {gpu: usd}, since: date, kwh_usd: n} - never leaves this machine
}

def load():
    global LOAD_ERROR
    cfg = copy.deepcopy(DEFAULTS)   # deep so mutable defaults (presets, lists) never alias
    with _LOCK:
        if not os.path.exists(CONFIG):
            LOAD_ERROR = None
            return cfg
        try:
            with open(CONFIG, encoding="utf-8-sig") as f:
                cfg.update(json.load(f))
            LOAD_ERROR = None
        except Exception as e:
            # An unreadable config.json used to look exactly like a fresh
            # install, and the next save() wrote defaults over it - silent total
            # loss of the user's settings. Quarantine the bytes before anything
            # can overwrite them, and remember why so the UI can say so.
            LOAD_ERROR = f"config.json could not be read ({e}); running on defaults"
            _quarantine(CONFIG)
        return cfg

def _quarantine(path):
    """Copy an unreadable file aside, write-once, so the original survives the
    next save(). Best-effort: never let this break startup."""
    bak = path + ".corrupt"
    try:
        if not os.path.exists(bak):
            import shutil
            shutil.copy2(path, bak)
    except OSError:
        pass
    return bak

def save(cfg):
    """Write config.json atomically: a crash or power loss mid-write leaves the
    previous file intact rather than a truncated one."""
    with _LOCK:
        atomicio.write_json(CONFIG, cfg)
    return cfg

def update(changes):
    """Atomic read-modify-write of config.json.

    Every caller that used to do `c = load(); c[k] = v; save(c)` should use this
    instead: those sequences interleave across request/worker threads and the
    last writer silently wins. Returns the full saved config.
    """
    with _LOCK:
        cfg = load()
        cfg.update(changes or {})
        return save(cfg)

def mutate(fn):
    """Atomic read-modify-write where the new value depends on the old one
    (nested dicts like presets / wiki_profiles / wiki_active). `fn` receives the
    loaded config and edits it in place; the result is saved under the lock.
    Returns fn's return value, so callers can hand back the sub-dict they built.
    """
    with _LOCK:
        cfg = load()
        out = fn(cfg)
        save(cfg)
        return out

def migrate():
    """One-time upgrade of an on-disk config.json for the Lite/Advanced feature.

    Runs at server startup. A config that predates this feature has no `ui_mode`
    key: classify it so returning users see no change. An install that already
    built llama.cpp (server_bin set) is treated as existing -> Advanced +
    onboarded; a fresh checkout -> Lite + not onboarded (so the wizard shows).
    Idempotent: a config already carrying `ui_mode` is returned unchanged.
    """
    with _LOCK:
        if not os.path.exists(CONFIG):
            return load()
        cfg = load()
        raw = {}
        try:
            with open(CONFIG, encoding="utf-8-sig") as f:
                raw = json.load(f)
        except Exception:
            raw = {}
        changed = False
        if "ui_mode" not in raw:
            existing = bool(cfg.get("server_bin"))
            cfg["ui_mode"] = "advanced" if existing else "lite"
            cfg["onboarded"] = existing
            changed = True

        # Issue #2 originally shipped a flat {model_id: preset_name} map.  The
        # same id can exist in both llama-family registries, so move that legacy
        # state into whichever engine was active when it was written.
        binds = raw.get("preset_bindings")
        if isinstance(binds, dict) and binds and all(isinstance(v, str) for v in binds.values()):
            engine = cfg.get("active_engine", "llamacpp")
            if engine not in PRESET_ENGINES:
                engine = "llamacpp"
            cfg["preset_bindings"] = {engine: dict(binds)}
            changed = True
        # The router always runs keyed (see network_policy.effective_key);
        # mint LlamaForge's own key before anything starts or calls it.
        if network_policy.ensure_local_key(cfg):
            changed = True
        if changed:
            save(cfg)
        return cfg

# ---------------- models.ini (BOM-free, comment-preserving) ----------------

# models.ini is edited the same read-modify-write way as config.json (set_keys,
# remove_section, apply_ctx_defaults) from request threads and from autotune's
# refine loop. Separate lock from _LOCK: the two files are independent, and
# apply_ctx_defaults holds this one across many set_keys calls.
_INI_LOCK = threading.RLock()

# A Windows drive-letter (C:\ or C:/) or UNC (\\host) path. os.path.isabs() only
# recognizes these when running ON Windows; a config.json written on a Windows
# box is still absolute when its paths are read anywhere else (e.g. CI), so match
# them directly rather than trust the host's path flavour.
_WIN_ABS = re.compile(r"^[A-Za-z]:[\\/]|^\\\\|^//")

def _abs(p):
    """Anchor a configured path to the data root, unless it is already absolute.

    The router is spawned detached and is handed this path as an argument, so it
    resolves any relative value against *its* CWD - whatever directory the user
    launched the panel from. config.example.json ships "./models.ini", so
    starting from anywhere but the repo root pointed llama-server at a different,
    usually nonexistent registry: it came up with 0 models and the dashboard
    looked like it had lost every model on restart.

    "Absolute" spans both path flavours on purpose: re-rooting a Windows user's
    "D:/models.ini" because the host happens to be POSIX would corrupt it.
    """
    if not p:
        return p
    if os.path.isabs(p) or _WIN_ABS.match(p):
        return p
    return os.path.normpath(os.path.join(paths.data_root(), p))

def ini_path(engine=None):
    """The selected (or active) engine's models.ini, as an absolute path.

    ik_llama gets its own registry because the two binaries accept different
    knobs; when the user has not named one, derive a sibling of the llama.cpp
    file. Split on the extension rather than str.replace(".ini", ...), which is
    a global replace and rewrites any directory that happens to contain ".ini"."""
    c = load()
    engine = engine or c.get("active_engine", "llamacpp")
    if engine == "ikllama":
        p = c.get("ik_llama_models_ini")
        if p:
            return _abs(p)
        stem, ext = os.path.splitext(_abs(c["models_ini"]))
        return stem + "-ikllama" + (ext or ".ini")
    return _abs(c["models_ini"])

def read_sections(path=None, raw=False):
    """Return {section: {key: value}} for all sections including [*].
    raw: keep each value's inline `; comment`, to write the line back as it was."""
    path = path or ini_path()
    if not path or not os.path.exists(path):
        return {}
    out, cur = {}, None
    with _INI_LOCK, open(path, encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            m = re.match(r"^\[(.+?)\]", s)
            if m:
                cur = m.group(1); out.setdefault(cur, {}); continue
            if cur is None or not s or s.startswith(";"):
                continue
            if "=" in s:
                k, v = s.split("=", 1)
                v = v.split(";", 1)[0].strip() if ";" in v and not raw else v.strip()
                out[cur][k.strip()] = v
    return out

def set_keys(section, updates, path=None):
    """Set/remove keys within a section, preserving all other lines/comments.
    updates: {key: value or None(remove)}. Creates the section if missing.
    New keys are inserted right after the section's last existing key line
    (before any trailing blank/comment lines), so they stay visually grouped."""
    path = path or ini_path()
    with _INI_LOCK:
        return _set_keys_locked(section, updates, path)

def _set_keys_locked(section, updates, path):
    lines = []
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            lines = f.read().split("\n")

    # locate the target section's [start, end) line range
    start = end = None
    for i, line in enumerate(lines):
        m = re.match(r"^\s*\[(.+?)\]", line)
        if m:
            if m.group(1) == section:
                start = i
            elif start is not None and end is None:
                end = i
                break
    if start is None:
        # create a fresh section at end of file
        if lines and lines[-1].strip() != "":
            lines.append("")
        lines.append(f"[{section}]")
        for k, v in updates.items():
            if v is not None:
                lines.append(f"{k} = {v}")
        _write(path, lines); return
    if end is None:
        end = len(lines)

    seen = set()
    out = lines[:start + 1]                    # keep header
    last_key_local = 0                          # index within body of last key line
    body = lines[start + 1:end]
    for j, line in enumerate(body):
        km = re.match(r"^\s*([\w.\-]+)\s*=", line)
        if km:
            last_key_local = j + 1
            if km.group(1) in updates:
                k = km.group(1); seen.add(k)
                continue                        # drop; re-added in place below if not None
    # rebuild body inserting updated/new keys after last key line
    new_body, inserted = [], False
    for j, line in enumerate(body):
        km = re.match(r"^\s*([\w.\-]+)\s*=", line)
        if km and km.group(1) in updates:
            if updates[km.group(1)] is not None:
                new_body.append(f"{km.group(1)} = {updates[km.group(1)]}")
        else:
            new_body.append(line)
        if j + 1 == last_key_local:          # even when that last key was just replaced
            for k, v in updates.items():
                if v is not None and k not in seen:
                    new_body.append(f"{k} = {v}"); seen.add(k)
            inserted = True
    if not inserted:  # section had no keys; add after header
        adds = [f"{k} = {v}" for k, v in updates.items() if v is not None and k not in seen]
        new_body = adds + new_body

    _write(path, out + new_body + lines[end:])

def _write(path, lines):
    """Atomic, BOM-free rewrite. models.ini is the router's source of truth for
    every model; a truncated one means the router loses them all."""
    atomicio.write_text(path, "\n".join(lines))

def remove_section(section, path=None):
    """Delete an entire [section] block (header + body up to the next section),
    preserving everything else in the file. Returns True if it was removed."""
    path = path or ini_path()
    with _INI_LOCK:
        return _remove_section_locked(section, path)

# ---------------- automatic MTP wiring ----------------

def reconcile_mtp_autowire(model_id, current, desired):
    """Return safe models.ini updates and record the values LlamaForge owns.

    ``desired`` contains speculative keys inferred by a scan. Previously
    auto-written values may be replaced or removed while unchanged; a missing,
    different, or manually deleted value is treated as a user override.
    Ownership is engine-scoped because each llama family has its own registry.
    """
    current = current or {}
    desired = desired or {}

    with _LOCK:
        cfg = load()
        engine = cfg.get("active_engine", "llamacpp")
        all_owned = cfg.get("mtp_auto_owned")
        if not isinstance(all_owned, dict):
            all_owned = {}
        before_owned = copy.deepcopy(all_owned)
        engine_owned = all_owned.get(engine)
        if not isinstance(engine_owned, dict):
            engine_owned = {}
        prior = engine_owned.get(model_id)
        if not isinstance(prior, dict) or "model" not in current:
            prior = {}

        updates, next_owned = {}, {}
        for key in ("spec-draft-model", "spec-type"):
            want = desired.get(key)
            before = prior.get(key)
            actual = current.get(key)
            if key in prior:
                if actual == before:
                    updates[key] = want
                    if want is not None:
                        next_owned[key] = str(want)
            elif want is not None and not actual:
                updates[key] = want
                next_owned[key] = str(want)

        if next_owned:
            engine_owned[model_id] = next_owned
        else:
            engine_owned.pop(model_id, None)
        if engine_owned:
            all_owned[engine] = engine_owned
        else:
            all_owned.pop(engine, None)
        if all_owned != before_owned:
            cfg["mtp_auto_owned"] = all_owned
            save(cfg)
        return updates

def _remove_section_locked(section, path):
    if not path or not os.path.exists(path):
        return False
    with open(path, encoding="utf-8-sig") as f:
        lines = f.read().split("\n")
    start = end = None
    for i, line in enumerate(lines):
        m = re.match(r"^\s*\[(.+?)\]", line)
        if m:
            if m.group(1) == section:
                start = i
            elif start is not None and end is None:
                end = i
                break
    if start is None:
        return False
    if end is None:
        end = len(lines)
    del lines[start:end]
    _write(path, lines)
    return True

# ---------------- knob presets ----------------

def get_presets():
    """Named knob sets from config.json, e.g. {"coding": {"temp": "0.2"}}."""
    p = load().get("presets")
    return p if isinstance(p, dict) else {}

def save_preset(name, settings):
    """Store a named preset. `settings` is {knob: value}; blank values are
    dropped so a preset only carries the knobs it actually pins. Returns the
    full preset map."""
    name = (name or "").strip()
    if not name:
        raise ValueError("preset name is required")
    clean = {k: str(v).strip() for k, v in (settings or {}).items()
             if str(v).strip() != ""}
    with _LOCK:
        cfg = load()
        presets = cfg.get("presets")
        if not isinstance(presets, dict):
            presets = {}
        presets[name] = clean
        cfg["presets"] = presets
        save(cfg)
        return presets

def delete_preset(name):
    """Remove a named preset and any model bindings that pointed at it. Returns
    True if the preset existed."""
    with _LOCK:
        cfg = load()
        presets = cfg.get("presets")
        if not (isinstance(presets, dict) and name in presets):
            return False
        del presets[name]
        cfg["presets"] = presets
        all_binds = _nested_preset_map(cfg, "preset_bindings")
        snapshots = _nested_preset_map(cfg, "preset_binding_snapshots")
        for engine, binds in list(all_binds.items()):
            removed = [model_id for model_id, preset in binds.items() if preset == name]
            for model_id in removed:
                del binds[model_id]
                snapshots.get(engine, {}).pop(model_id, None)
            if not binds:
                all_binds.pop(engine, None)
            if engine in snapshots and not snapshots[engine]:
                snapshots.pop(engine)
        cfg["preset_bindings"] = all_binds
        cfg["preset_binding_snapshots"] = snapshots
        for prof in (cfg.get("profiles") or {}).values():
            if isinstance(prof, dict) and prof.get("preset") == name:
                prof["preset"] = ""        # the profile still launches, without it
        save(cfg)
        return True

# ---------------- launch profiles ----------------
# A profile is model + (optional) preset + (optional) pinned prebuilt engine,
# launched in one click. The engine is stored as the install's directory name
# under engines/, never a path, so a profile can only ever point at a build
# list_installs() reports.

def get_profiles():
    p = load().get("profiles")
    return p if isinstance(p, dict) else {}

def save_profile(name, prof):
    name = (name or "").strip()
    prof = prof or {}
    model = str(prof.get("model") or "").strip()
    engine = str(prof.get("engine") or "").strip()
    if not name:
        raise ValueError("profile name is required")
    if not model:
        raise ValueError("profile needs a model")
    if engine and (engine != os.path.basename(engine) or engine in (".", "..")
                   or "/" in engine or "\\" in engine):
        raise ValueError(f"not an engine build name: {engine!r}")
    clean = {"model": model,
             "backend": str(prof.get("backend") or "llamacpp").strip(),
             "preset": str(prof.get("preset") or "").strip(),
             "engine": engine}
    with _LOCK:
        cfg = load()
        profiles = cfg.get("profiles")
        if not isinstance(profiles, dict):
            profiles = {}
        # "recipe" marks an import from a stranger; editing the profile in the
        # UI must not launder that away (launch re-filters its preset)
        source = prof.get("source") or (profiles.get(name) or {}).get("source")
        if source == "recipe":
            clean["source"] = "recipe"
        profiles[name] = clean
        cfg["profiles"] = profiles
        save(cfg)
        return profiles

def delete_profile(name):
    with _LOCK:
        cfg = load()
        profiles = cfg.get("profiles")
        if not (isinstance(profiles, dict) and name in profiles):
            return False
        del profiles[name]
        cfg["profiles"] = profiles
        save(cfg)
        return True

# ---------------- preset bindings ----------------
# A binding names the preset a model defaults to.  Snapshots contain only the
# exact values LlamaForge materialized, so route reconciliation can distinguish
# its defaults from values the user wrote.  Both maps are engine-scoped because
# llama.cpp and ik_llama have independent models.ini registries.

def _preset_engine(cfg, engine=None):
    engine = (engine or cfg.get("active_engine") or "llamacpp").strip()
    if engine not in PRESET_ENGINES:
        raise ValueError(f"presets are not supported for engine: {engine}")
    return engine

def _scoped_preset_map(cfg, key, engine=None):
    """Return one engine's state, accepting the pre-engine flat binding map."""
    engine = _preset_engine(cfg, engine)
    raw = cfg.get(key)
    if not isinstance(raw, dict):
        return {}
    if key == "preset_bindings" and raw and all(isinstance(v, str) for v in raw.values()):
        active = _preset_engine(cfg)
        return dict(raw) if engine == active else {}
    scoped = raw.get(engine)
    return dict(scoped) if isinstance(scoped, dict) else {}

def _nested_preset_map(cfg, key):
    """Normalize mutable preset state to {engine: {...}}."""
    raw = cfg.get(key)
    if not isinstance(raw, dict):
        return {}
    if key == "preset_bindings" and raw and all(isinstance(v, str) for v in raw.values()):
        return {_preset_engine(cfg): dict(raw)}
    return {engine: dict(values) for engine, values in raw.items()
            if engine in PRESET_ENGINES and isinstance(values, dict)}

def get_bindings(engine=None):
    cfg = load()
    return _scoped_preset_map(cfg, "preset_bindings", engine)

def get_binding_snapshots(engine=None):
    cfg = load()
    return _scoped_preset_map(cfg, "preset_binding_snapshots", engine)

def get_binding_snapshot(model_id, engine=None):
    snapshot = get_binding_snapshots(engine).get(model_id)
    return dict(snapshot) if isinstance(snapshot, dict) else {}

def set_binding_snapshot(model_id, snapshot, engine=None):
    """Record the knobs currently owned for one model, dropping empty state."""
    with _LOCK:
        cfg = load()
        engine = _preset_engine(cfg, engine)
        snapshots = _nested_preset_map(cfg, "preset_binding_snapshots")
        scoped = snapshots.setdefault(engine, {})
        clean = {str(k): str(v) for k, v in (snapshot or {}).items()}
        if clean:
            scoped[model_id] = clean
        else:
            scoped.pop(model_id, None)
        if not scoped:
            snapshots.pop(engine, None)
        cfg["preset_binding_snapshots"] = snapshots
        save(cfg)
        return dict(scoped)

def bind_preset(model_id, name, engine=None):
    """Bind model_id to preset `name` (or unbind when name is ""). Raises if the
    preset does not exist. Returns the full bindings map."""
    model_id = (model_id or "").strip()
    if not model_id:
        raise ValueError("model id is required")
    name = (name or "").strip()
    with _LOCK:
        cfg = load()
        engine = _preset_engine(cfg, engine)
        all_binds = _nested_preset_map(cfg, "preset_bindings")
        binds = all_binds.setdefault(engine, {})
        if name == "":
            binds.pop(model_id, None)
        else:
            if name not in (cfg.get("presets") or {}):
                raise ValueError(f"unknown preset: {name}")
            binds[model_id] = name
        if not binds:
            all_binds.pop(engine, None)
        cfg["preset_bindings"] = all_binds
        save(cfg)
        if name == "":
            set_binding_snapshot(model_id, {}, engine)
        return dict(binds)

def unbind_preset(model_id, engine=None):
    """Remove a model's binding. Returns True if it had one."""
    with _LOCK:
        cfg = load()
        engine = _preset_engine(cfg, engine)
        all_binds = _nested_preset_map(cfg, "preset_bindings")
        binds = all_binds.get(engine, {})
        existed = model_id in binds
        if existed:
            del binds[model_id]
            if not binds:
                all_binds.pop(engine, None)
            cfg["preset_bindings"] = all_binds
        snapshots = _nested_preset_map(cfg, "preset_binding_snapshots")
        scoped = snapshots.get(engine, {})
        had_snapshot = model_id in scoped
        if had_snapshot:
            del scoped[model_id]
            if not scoped:
                snapshots.pop(engine, None)
            cfg["preset_binding_snapshots"] = snapshots
        if existed or had_snapshot:
            save(cfg)
        return existed

def prune_binding(model_id, engine=None):
    """Drop a deleted model's binding. Alias of unbind_preset for call-site
    clarity."""
    return unbind_preset(model_id, engine)

# ---------------- vision on/off (the projector file stays put) ----------------
# llama-server builds a vision model whenever mmproj has a path, so --no-mmproj
# can't override an explicit line: off removes the line and parks its path here.

def vision_parked(engine=None):
    """{model_id: parked mmproj path} for one engine."""
    return _scoped_preset_map(load(), "vision_off", engine)

def _set_parked(model_id, path, engine=None):
    with _LOCK:
        cfg = load()
        engine = _preset_engine(cfg, engine)
        parked = _nested_preset_map(cfg, "vision_off")
        scoped = parked.setdefault(engine, {})
        if path:
            scoped[model_id] = path
        else:
            scoped.pop(model_id, None)
        if not scoped:
            parked.pop(engine, None)
        cfg["vision_off"] = parked
        save(cfg)

def set_vision(model_id, on, engine=None):
    """Turn a model's projector on or off. Raises ValueError when there is
    nothing to turn off, or the parked file has gone. Returns {vision, mmproj}."""
    path = ini_path(engine)
    current = read_sections(path).get(model_id, {}).get("mmproj")
    parked = vision_parked(engine).get(model_id)
    if on:
        if current:
            return {"vision": True, "mmproj": current}
        if not parked:
            raise ValueError("this model has no vision projector to turn on")
        if not os.path.exists(_abs(parked)):
            raise ValueError(f"the projector file is gone: {os.path.basename(parked)}")
        set_keys(model_id, {"mmproj": parked}, path)
        _set_parked(model_id, None, engine)
        return {"vision": True, "mmproj": parked}
    if not current:
        if parked:
            return {"vision": False, "mmproj": parked}
        raise ValueError("this model has no vision projector")
    _set_parked(model_id, current, engine)      # park first: a crash never loses the path
    set_keys(model_id, {"mmproj": None}, path)
    return {"vision": False, "mmproj": current}

def repark_vision(model_id, path, engine=None):
    """A rescan found this parked model's projector (maybe a newer file)."""
    if path and model_id in vision_parked(engine):
        _set_parked(model_id, path, engine)

def prune_vision(model_id, engine=None):
    _set_parked(model_id, None, engine)

def bindings_for_preset(name, engine=None):
    """Model ids bound to preset `name`."""
    return [m for m, n in get_bindings(engine).items() if n == name]

# ---------------- automatic ctx-size defaults ----------------

LEGACY_GLOBAL_CTX = str(gguf.CTX_FULL)   # "150000": what old versions forced into [*]

def apply_ctx_defaults(path=None):
    """Clamp per-model ctx-size values that over-extend the GGUF's trained length.

    Runs on every panel startup, so it only ever fixes an impossible value; it
    never adds a ctx-size and never touches [*]. Context is llama.cpp's --fit's
    job: it picks the largest window that fits the free VRAM at load, and a
    pinned ctx-size (global or per model) turns fit off entirely. Older versions
    wrote [*] ctx-size = 150000 on every startup, overruling the user and
    defeating fit; release_legacy_ctx_pin() undoes that once.

    Returns {"changed": [section, ...]}.
    """
    path = path or ini_path()
    if not path or not os.path.exists(path):
        return {"changed": []}
    # Held across the whole scan+rewrite so a concurrent set_keys between the
    # read and the writes isn't silently reverted.
    with _INI_LOCK:
        secs = read_sections(path)
        changed = []
        for sec, kv in secs.items():
            if sec == "*" or not kv.get("model") or kv.get("ctx-size") is None:
                continue
            d = gguf.default_ctx(kv["model"])
            if not d:                       # unknown, or it reaches the old global
                continue
            try:
                over = int(kv["ctx-size"]) > d
            except ValueError:              # unparseable: the user's problem, not ours
                continue
            if over:
                _set_keys_locked(sec, {"ctx-size": str(d)}, path)
                changed.append(sec)
        return {"changed": changed}

def release_legacy_ctx_pin(path=None):
    """Drop the [*] ctx-size = 150000 old versions forced in, once per
    models.ini (recorded in config.json), so a value the user sets afterwards
    is theirs. Returns True if it removed the pin."""
    path = path or ini_path()
    if not path or not os.path.exists(path):
        return False
    key = os.path.normcase(os.path.abspath(path))
    with _LOCK:
        cfg = load()
        done = cfg.get("ctx_pin_released")
        done = list(done) if isinstance(done, list) else []
        if key in done:
            return False
        with _INI_LOCK:
            pinned = read_sections(path).get("*", {}).get("ctx-size") == LEGACY_GLOBAL_CTX
            if pinned:
                _set_keys_locked("*", {"ctx-size": None}, path)
        cfg["ctx_pin_released"] = done + [key]
        save(cfg)
        return pinned

def ensure_models_ini(path=None, defaults=None):
    """Create models.ini with a [*] global section if it isn't there yet.

    llama-server refuses to start without this file, and on a fresh checkout
    nothing created it: the repo ships no models.ini (it's per-machine), so the
    very first launch failed with a bind-less router and an empty dashboard.
    Runs on every startup and is idempotent - an existing file, even one with no
    [*] section, is left exactly as the user wrote it.

    Returns True if the file was created.
    """
    path = path or ini_path()
    with _INI_LOCK:
        if os.path.exists(path):
            return False
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("; LlamaForge model registry - read by llama-server's router.\n"
                    "; Sections are model ids; keys are llama-server flags.\n"
                    "version = 1\n\n[*]\n")
        # no ctx-size: llama.cpp's --fit sizes context at load (see apply_ctx_defaults)
        if defaults:
            _set_keys_locked("*", defaults, path)
        return True
