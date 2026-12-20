"""The LlamaForge JSON API: one named handler per route, plus the tables that
map a path to it.

Why this is a table and not an if-chain: every handler here is a plain function
of (request) -> (status, payload), so it can be called directly from a test with
no socket, no threads and no live router. The dispatch in server.py does nothing
but look the path up, which keeps HTTP plumbing and API behaviour separable.

Handler contract
----------------
    def handler(req) -> (status, payload) | (status, payload, content_type)

`req` is a Req: .body (parsed JSON for POST, {} for GET), .qs (parsed query
string, values already unwrapped to single strings), and .headers (lower-cased).
Returning a dict/list gets JSON-encoded; returning bytes/str needs a
content_type. Raising ApiError(status, message) produces {"error": message}.

Streaming responses (the Anthropic and OpenAI SSE proxies) are not in these
tables: they write to the socket themselves and stay in server.py.

Layout
------
Handlers live in per-area modules (routes_system, routes_hub, routes_slots,
routes_elastic, ...). This file keeps what they share: module state, the core
helpers, the route tables and the REGISTRY/SLOTS/FORGE bundles, and re-imports
every handler so routes.<name> works everywhere. Area modules do
`import routes as R` and call shared names as R.<name> at call time, so a test
that patches routes.<name> reaches them too. New area code follows the same
rules: no module-level state or `global` there (put it here), vars(R) rather
than globals(), and add the module to the re-import block below.
"""
import paths
from datetime import date
import contextlib, json, os, re, subprocess, sys, threading, time, urllib.request, urllib.error, urllib.parse

import config, argspec, hardware, osplat, prereqs, scanner, hub, router_ctl, stats, telemetry
import autotune, anthropic_shim, agentsetup, clientsetup, network_policy, wiki, docs
import feed, selfupdate, appinstall, profiles, recipes, gallery, starters
import vram_predict, gpuprobe
import wsl, vllm_ctl, vllm_registry, vllm_setup, vllm_job, vllm_hub, vllm_download
import gguf, diag, backends, prebuilt, version, slots, slotctl, slotproc, builds, compat
import idle, reclaim, tmpldoctor, samplers, reupload, mcp_server, ollama, piinstall, tts, logfiles, loadprog, gamemode, footprint, elastic, slotkeep
import service, prices, payback
import npu_probe, npu_registry, npu_ctl, npu_proxy, cpu_ctl
import claudelaunch, rigcard, watchdog, phone, arena, proving, prtry, prbench, batchapi, batchrun, stt, xray
import base64
from builder import BuildManager
from embers import panel as embers_panel
import forge_panel
import desktopmode

# vLLM is managed through WSL2, so the whole vLLM surface is Windows-only.
VLLM_SUPPORTED = osplat.IS_WIN

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB     = os.path.join(ROOT, "web")
LOGDIR  = paths.data("logs")
# Each engine records the binary its own build produced (see _record_server_bin).
# Resolved at call time, so the helper can live further down with its siblings.
BUILDER_LLAMA   = BuildManager(LOGDIR, "build",
                               on_built=lambda p: _record_server_bin("server_bin", p))
BUILDER_IKLLAMA = BuildManager(LOGDIR, "build-ikllama",
                               on_built=lambda p: _record_server_bin("ik_llama_server_bin", p))

def _builder_for(target):
    return BUILDER_IKLLAMA if target == "ikllama" else BUILDER_LLAMA
DOWNLOADS = hub.DownloadManager()
# Its own manager: the shared one registers finished files into models.ini,
# which would offer the speech model to the router as a chat model.
TTS_DOWNLOADS = hub.DownloadManager()
TTS = tts.Speaker()
APP_UPDATE = selfupdate.UpdateJob(ROOT)

VLLM_SETUP_JOB = vllm_job.WslJob(LOGDIR, "vllm-setup.log")

# The engine registry is built at the bottom of this module, once the helpers it
# depends on (model_state, router, cfg, vllm_mgr, ...) exist. Backends receive
# this module itself as their dependency bundle: it keeps them free of import
# cycles and lets a test hand in a stub with the same handful of functions.
REGISTRY = None


class ApiError(Exception):
    """Raise from a handler to return an error payload with a status."""
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


class Req:
    """One request, reduced to what handlers actually need."""
    __slots__ = ("body", "qs", "headers", "path")

    def __init__(self, body=None, qs=None, headers=None, path=""):
        self.body = body or {}
        self.qs = qs or {}
        self.headers = headers or {}
        self.path = path

    def q(self, name, default=""):
        """First value of a query parameter."""
        return self.qs.get(name, default)

    def flag(self, name):
        return str(self.qs.get(name, "")).lower() in ("1", "true", "yes")


# ---------------------------------------------------------------- shared state
_VLLM = None
_VLLM_DL = None
_SCHEMA = None          # cached knob schema (active engine)
_SCHEMA_KEY = None      # (server_bin, mtime) the cache was built from
_IK_SCHEMA = None       # cached schema for ik_llama binary
_IK_SCHEMA_KEY = None
_VLLM_SCHEMA = None

# Saving router-affecting config and restarting the process is one transaction.
# ThreadingHTTPServer may run network and engine mutations concurrently; without
# this boundary, the file and the live router can end up describing different
# settings.  RLock keeps it safe for future lifecycle helpers to compose.
_ROUTER_LIFECYCLE_LOCK = threading.RLock()


def cfg():          return config.load()
def router_base():  return f"http://127.0.0.1:{cfg()['router_port']}"


_NPU = None


def npu_mgr():
    """Lazily build the NPU (FastFlowLM) manager from current config."""
    global _NPU
    c = cfg()
    flm = npu_probe.find_flm(c.get("flm_bin", ""))
    if _NPU is None:
        _NPU = npu_ctl.Manager(flm, c.get("npu_port", 8082), LOGDIR)
        _NPU.reconcile()
    else:
        _NPU.flm_bin, _NPU.port = flm, c.get("npu_port", 8082)
    return _NPU


def npu_schema():
    return npu_ctl.schema()


_CPU = None


def cpu_mgr():
    """Lazily build the CPU engine manager (llama-server, -dev none) from config."""
    global _CPU
    c = cfg()
    sbin, port = c.get("server_bin", ""), c.get("cpu_port", cpu_ctl.DEFAULT_PORT)
    if _CPU is None:
        _CPU = cpu_ctl.Manager(sbin, port, LOGDIR)
        _CPU.reconcile()
    else:
        _CPU.binary, _CPU.port = sbin, port
    return _CPU


def cpu_schema():
    return cpu_ctl.schema()


def vllm_mgr():
    """Lazily build the vLLM manager from current config."""
    global _VLLM
    c = cfg()
    distro = c.get("wsl_distro") or wsl.default_distro()
    if _VLLM is None:
        _VLLM = vllm_ctl.Manager(
            distro=distro, port=c.get("vllm_port", 8081),
            venv="~/.llamaforge/vllm-venv", logdir=LOGDIR)
        _VLLM.reconcile()
    else:
        _VLLM.distro = distro
        _VLLM.port = c.get("vllm_port", 8081)
    return _VLLM


def vllm_dl():
    global _VLLM_DL
    c = cfg()
    distro = c.get("wsl_distro") or wsl.default_distro()
    if _VLLM_DL is None:
        _VLLM_DL = vllm_download.Manager(distro)
    else:
        _VLLM_DL.distro = distro
    return _VLLM_DL


def _tail_file(path, n):
    return logfiles.tail_lines(path, n)   # never the whole file (issue #26)


def router_log_tail(n=400):
    err = _tail_file(os.path.join(LOGDIR, "router.err.log"), n)
    out = _tail_file(os.path.join(LOGDIR, "router.out.log"), n)
    if not err and not out:
        return "(no router log yet - restart LlamaForge to start capturing router.err.log / router.out.log)"
    return "".join(out) + ("\n--- stderr ---\n" if out and err else "") + "".join(err)


def vllm_log_tail(n=400):
    err = _tail_file(os.path.join(LOGDIR, "vllm.err.log"), n)
    out = _tail_file(os.path.join(LOGDIR, "vllm.out.log"), n)
    if not err and not out:
        return "(no vLLM log yet - load a vLLM model to start capturing vllm.out/err.log)"
    return "".join(out) + ("\n--- stderr ---\n" if out and err else "") + "".join(err)


def total_vram_mib():
    return sum(g["total"] for g in _gpu_telemetry() if "total" in g)


def vram_snapshot_mib():
    """(total, used) VRAM across GPUs from one nvidia-smi call.  `used` counts
    everything on the cards right now: other apps and any loaded model."""
    gpus = [g for g in _gpu_telemetry() if "total" in g]
    return sum(g["total"] for g in gpus), sum(g.get("used", 0) for g in gpus)


def download_dir():
    c = cfg()
    if c.get("model_dirs"):
        return os.path.join(c["model_dirs"][0], "LlamaForge-downloads")
    return paths.data("models")


def _agent_endpoint(agent):
    c = cfg()
    if agent == "claude-code":
        return f"http://127.0.0.1:{desktopmode.port(c, 'panel_port', 8090)}"   # shim binds localhost only
    host = router_ctl.lan_ip() if c.get("router_host", "127.0.0.1") != "127.0.0.1" else "127.0.0.1"
    return f"http://{host}:{c['router_port']}/v1"


def _agent_endpoint_for(agent, inject, c=None):
    c = c or cfg()
    if agent == "claude-code":
        return f"http://127.0.0.1:{desktopmode.port(c, 'panel_port', 8090)}"
    if inject:
        return f"http://127.0.0.1:{desktopmode.port(c, 'panel_port', 8090)}/v1"
    return _llama_client_endpoint(c) + "/v1"


_AGENT_CONTEXT_FILE = {"claude-code": ".claude/CLAUDE.md",
                       "codex": ".codex/AGENTS.md", "pi": ".pi/AGENTS.md"}


def _wiki_export(body):
    agent = body.get("agent", "")
    path = body.get("path", "")
    composed = wiki.compose(body.get("profile", ""))
    if not path:
        rel = _AGENT_CONTEXT_FILE.get(agent)
        if not rel:
            return {"error": f"unknown agent: {agent}"}
        path = os.path.join(os.path.expanduser("~"), *rel.split("/"))
    return wiki.export_agent_file(path, composed)


# ---------- router proxy ----------
def router(path, method="GET", body=None, timeout=30):
    c = cfg()
    url = f"http://127.0.0.1:{c['router_port']}" + path
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    key = network_policy.effective_key(c)
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=data, method=method,
                                 headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode())
        except Exception: return e.code, {"error": str(e)}
    except Exception as e:
        return 599, {"error": str(e)}


def reload_presets():
    """Make the router re-read models.ini; (status, body) of the request that
    did it. Builds disagree on the route: current llama.cpp reloads on
    GET /models?reload=1 and has no POST /models/reload (404), while builds
    that keep GET /models read-only reload on the POST and answer the query
    form with a plain listing. Try the POST, fall back to the query form when
    the route isn't there, so every build reloads exactly once."""
    status, out = router("/models/reload", "POST", {})
    if status in (404, 405):
        status, out = router("/models?reload=1")
    if status == 599:
        out = {"error": f"could not reach the router to reload models.ini: {out.get('error')}"}
    return status, out


def _sse_target():
    c = cfg()
    key = network_policy.effective_key(c)
    return (f"http://127.0.0.1:{c['router_port']}/models/sse",
            {"Authorization": "Bearer " + key} if key else {})


LOADPROG = loadprog.LoadProgress(_sse_target)


def gpus():
    return hardware.detect_gpus_verbose() if hasattr(hardware, "detect_gpus_verbose") else _gpu_telemetry()


def _gpu_telemetry():
    if osplat.IS_MAC:
        return osplat.mac_gpu_telemetry()
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=8,
            creationflags=router_ctl.CREATE_NO_WINDOW if osplat.IS_WIN else 0)
    except Exception as e:
        return _OTHER_GPUS.get() or [{"error": str(e)}]
    def num(v):
        try:
            return int(v)
        except ValueError:            # "[N/A]" on cards that don't report it
            return None
    res = []
    for ln in out.strip().splitlines():
        f = [x.strip() for x in ln.split(",")]
        if len(f) >= 6:
            index, used, total = num(f[0]), num(f[2]), num(f[3])
            if None in (index, used, total):
                continue              # a GPU without memory figures tells us nothing
            res.append({"index": index, "name": f[1], "used": used,
                        "total": total, "util": num(f[4]), "temp": num(f[5])})
    return res or _OTHER_GPUS.get()


# No NVIDIA answer: AMD / Intel memory from the engine's own --list-devices (or
# amdgpu sysfs). Starting llama-server costs ~1 s, so look at most every 30 s.
_OTHER_GPUS = telemetry.TimedCache(lambda: gpuprobe.other_gpus(cfg().get("server_bin")), ttl=30)


# nvidia-smi startup is most of /api/state's response time (and is slower under
# WSL2).  A ten-second snapshot keeps the dashboard live without launching a
# process for every browser poll or every open tab.
_GPU_TELEMETRY = telemetry.TimedCache(_gpu_telemetry, ttl=10)


def _cached_schema(bin_path, cache_holder):
    """Schema cache keyed on (binary path, mtime). Returns (schema, key)."""
    schema, key = cache_holder
    try:
        new_key = (bin_path, os.path.getmtime(bin_path))
    except OSError:
        new_key = (bin_path, None)
    if schema is None or key != new_key or schema.get("error"):
        schema = argspec.build_schema(bin_path)
        key = new_key
    return schema, key


def schema(engine=None):
    """Knob schema for `engine` (default: the active one), cached per
    (server_bin, mtime)."""
    global _SCHEMA, _SCHEMA_KEY
    c = cfg()
    if (engine or c.get("active_engine")) == "ikllama":
        return ik_schema()
    bin_ = c["server_bin"]
    _SCHEMA, _SCHEMA_KEY = _cached_schema(bin_, (_SCHEMA, _SCHEMA_KEY))
    return _SCHEMA


def ik_schema():
    """Knob schema specifically for ik_llama's binary."""
    global _IK_SCHEMA, _IK_SCHEMA_KEY
    bin_ = cfg().get("ik_llama_server_bin", "")
    if not bin_:
        return {"error": "ik_llama_server_bin not configured"}
    _IK_SCHEMA, _IK_SCHEMA_KEY = _cached_schema(bin_, (_IK_SCHEMA, _IK_SCHEMA_KEY))
    return _IK_SCHEMA


def vllm_schema():
    global _VLLM_SCHEMA
    if _VLLM_SCHEMA is None:
        import vllm_argspec
        c = cfg()
        distro = c.get("wsl_distro") or wsl.default_distro()
        _VLLM_SCHEMA = vllm_argspec.build_schema(distro, "~/.llamaforge/vllm-venv")
    return _VLLM_SCHEMA


def installed_repos(results, ini_sections, vllm_ids):
    """Which Discover results are already on this machine. GGUF downloads land
    in a '<org>--<name>' folder that models.ini paths retain; vLLM registry
    keys are the repo ids themselves."""
    blob = " ".join(kv.get("model", "") for kv in ini_sections.values())
    vset = set(vllm_ids)
    out = []
    for r in results:
        repo = r.get("repo", "")
        if repo and (repo in vset or repo.replace("/", "--") in blob):
            out.append(repo)
    return out


def vllm_save(model_id, settings, is_running, restart):
    """Persist knob changes; restart the process if the model is loaded
    (vLLM has no hot reload). Returns whether a restart was triggered."""
    vllm_registry.set_settings(model_id, settings)
    if is_running:
        restart(model_id)
        return True
    return False


# ---------- model list (router status + ini settings) ----------
def model_state():
    st, data = router("/models")
    rmap = {m["id"]: m for m in data.get("data", [])} if st == 200 else {}
    ini  = config.read_sections()
    glob = ini.get("*", {})
    models = []
    for mid, rm in rmap.items():
        if mid == "default":
            continue
        sect = ini.get(mid, {})
        models.append({
            "id": mid,
            "status": rm.get("status", {}).get("value", "unknown"),
            "failed": rm.get("status", {}).get("failed", False),
            "modalities": rm.get("architecture", {}).get("input_modalities", ["text"]),
            "in_ini": mid in ini,
            "settings": sect,       # only keys explicitly set for this model
            "eff_ctx": _eff(rm, glob, "ctx-size", "--ctx-size"),
            "file_gib": _file_gib(sect.get("model")),
        })
    # also expose ini-only models not yet known to a (possibly-down) router
    for name in ini:
        if name != "*" and name not in rmap:
            models.append({"id": name, "status": "offline", "failed": False,
                           "modalities": ["text"], "in_ini": True,
                           "settings": ini[name], "eff_ctx": ini[name].get("ctx-size", glob.get("ctx-size", "?")),
                           "file_gib": _file_gib(ini[name].get("model"))})
    _overlay_procs(models)
    parked = config.vision_parked()
    for m in models:
        if m["id"] in parked:
            m["vision_off"] = True    # projector parked; the editor offers it back
    LOADPROG.attach(models)
    models.sort(key=lambda m: (m["status"] != "loaded", m["id"]))
    return {"models": models, "global": glob}


def _overlay_procs(models):
    """A model pinned to another build runs in its own process: the router
    lists it as unloaded, so its row takes the process's state and port."""
    procs = PROCS.status()
    pins = cfg().get("model_builds") or {}
    for m in models:
        p = procs.get(m["id"])
        if p:
            s = slotctl.proc_status(p)
            m.update(status=s["value"], failed=bool(s.get("failed")), endpoint=p["endpoint"],
                     process={"port": p["port"], "pid": p["pid"], "exit_code": p.get("exit_code")})
        if isinstance(pins, dict) and pins.get(m["id"]):
            m["build"] = pins[m["id"]]


def _file_gib(path):
    """Model file size in GiB, or None (missing path / file gone)."""
    try:
        return round(gguf.total_size(path) / 1024**3, 2) if path else None
    except OSError:
        return None


def _eff(rm, glob, key, flag):
    args = rm.get("status", {}).get("args", [])
    if flag in args:
        return args[args.index(flag) + 1]
    return glob.get(key, "?")


# ---------- auto-tune ----------
def _find_model(model_id):
    for m in model_state().get("models", []):
        if m.get("id") == model_id:
            return m
    return None


def _autotune_recommend(body):
    mid = body.get("model", "")
    intent = body.get("intent", "balanced")
    m = _find_model(mid)
    if not m:
        return {"error": f"unknown model: {mid}"}
    # model_state() rows normally nest the file path under settings.model;
    # fall back to a top-level "model" key so callers passing a flatter shape
    # (e.g. tests) still work.
    path = m.get("model") or (m.get("settings") or {}).get("model") or ""
    meta = gguf.metadata(path) or {}
    try:
        size = gguf.total_size(path)
    except OSError:
        size = None
    hw = {"gpus": hardware.detect_gpus(), "cpu": hardware.detect_cpu()}
    pred = None
    try:
        if cfg().get("vram_predict_enabled", True) and path:
            pred = vram_predict.predict_local(path, size_bytes=size, cfg=cfg())
    except Exception:
        pred = None
    rec = autotune.recommend(meta, hw, intent, size_bytes=size, prediction=pred)
    rec.update({"model": mid, "intent": intent})
    return rec


def _autotune_refine(body):
    mid = body.get("model", "")
    intent = body.get("intent", "balanced")
    base = body.get("knobs")
    m = _find_model(mid)
    if not m:
        return {"error": f"unknown model: {mid}"}
    # If no base knobs provided, generate them via recommend first.
    if not base:
        rec = _autotune_recommend({"model": mid, "intent": intent})
        if "error" in rec:
            return rec
        base = rec.get("knobs") or {}

    was_running = (_model_status(mid) or {}).get("value") in slotctl.RUNNING
    main = SLOTS._main()
    # beside another main it's tuned where it would run: as a worker
    role = "main" if main == mid or not (main or was_running) else "worker"
    before = config.read_sections(raw=True).get(mid, {})
    touched = set()

    def load_fn(knobs):
        clean = _clean_settings(knobs)              # blank = unset (left to --fit)
        touched.update(clean)
        _apply_knobs_and_reload(mid, clean)
        _load_and_wait(mid, role)

    out = autotune.refine(base, intent, load_fn, lambda: _measure_tok_s(mid))
    # benchmarking isn't saving: models.ini goes back to what the user wrote and
    # the model to how it was found; the UI offers the winner as unsaved changes
    if touched:
        _apply_knobs_and_reload(mid, {k: before.get(k) for k in touched})
        if was_running:
            try:
                _load_and_wait(mid, role)
            except RuntimeError as e:
                out["restore_error"] = str(e)
    out["model"] = mid
    return out


def _model_base(mid):
    """Where mid answers: its own process's port, or the router's."""
    return (PROCS.status().get(mid) or {}).get("endpoint") or router_base()


def _measure_tok_s(mid):
    """Send a real completion request and measure tok/s (generation only, excludes prompt eval)."""
    prompt = "Write a Python function that computes the Fibonacci sequence iteratively. Explain your approach briefly."
    payload = {"model": mid, "prompt": prompt, "n_predict": 200, "stream": True}
    url = _model_base(mid) + "/completion"
    data = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    key = network_policy.effective_key(cfg())
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers=headers)
    tokens = 0
    first_tok = None
    last_tok = None
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            for line in r:
                line = line.decode().strip()
                if not line or not line.startswith("data: "):
                    continue
                try:
                    obj = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                if obj.get("stop"):
                    break
                content = obj.get("content", "")
                if content:
                    tokens += 1
                    now = time.monotonic()
                    if first_tok is None:
                        first_tok = now
                    last_tok = now
    except Exception:
        return 0.0
    if first_tok is None or last_tok is None or tokens < 10:
        return 0.0
    elapsed = last_tok - first_tok
    if elapsed < 0.01:
        return 0.0
    return round(tokens / elapsed, 1)


# ---------- unified model list (llama.cpp + vLLM) ----------
STATE_MAP = {"ready": "loaded", "loading": "loading", "starting": "loading",
             "failed": "offline", "stopped": "offline"}


def merge_vllm_models(base, vllm_status, vllm_ids, router_port):
    """Deprecated: superseded by backends.Registry.state(), which asks each
    engine for its own rows instead of grafting one engine onto another. Kept
    because it is the documented shape of a model row."""
    """Tag every existing (llama.cpp) row and append vLLM rows.
    base is model_state()'s dict; vllm_status is Manager.status();
    vllm_ids is vllm_registry.models()."""
    llama_ep = f"http://127.0.0.1:{router_port}"
    for m in base["models"]:
        m["backend"] = "llamacpp"
        if m.get("status") == "loaded":
            m["endpoint"] = llama_ep
    live = {i["model_id"]: i for i in vllm_status}
    for mid in vllm_ids:
        inst = live.get(mid)
        status = STATE_MAP.get(inst["state"], "offline") if inst else "offline"
        entry = vllm_registry.load().get(mid, {})
        row = {"id": mid, "backend": "vllm", "status": status,
               "failed": bool(inst and inst["state"] == "failed"),
               "modalities": ["text"], "in_ini": True,
               "settings": entry.get("settings", {}),
               "eff_ctx": vllm_registry.effective_settings(mid).get("max-model-len", "?"),
               "file_gib": round(entry.get("size_bytes", 0) / 1024**3, 2)
                           if entry.get("size_bytes") else None}
        if inst and status == "loaded":
            row["endpoint"] = inst["endpoint"]
        base["models"].append(row)
    return base


# ---------- handlers ----------
# Handlers live in per-area modules; re-imported here for the route tables
# below and so routes.<name> keeps working for server.py, tests and the
# REGISTRY/SLOTS bundles. Each module reaches shared state as R.<name>.
from routes_anthropic import (  # noqa: E402
    _resolve_anthropic_model, _shim_auth_ok, _inject_openai_system, _inject_anthropic_system,
    _anthropic_messages, _write_anthropic_stream, post_count_tokens,
)
from routes_system import (  # noqa: E402
    get_state, _public_config, get_schema, get_gpus,
    get_setup, get_build_info, get_build_log, get_router_log,
    get_stats, get_rig, get_feed, post_app_update,
    post_app_restart, post_stats_reset, get_prices, post_prices_refresh,
    post_prices_settings, _idle_supported, get_idle, get_service,
    post_service, post_idle, _last_used, _network_status,
    get_network, _network_error, post_network, _post_network_locked,
    _path_key, get_starters, post_setup_install, post_build_start,
    get_mcp_setup, get_pi_status, _pi_job, post_pi_install,
    post_pi_remove, get_docs, get_docs_page,
)
from routes_phone import (  # noqa: E402
    _phone_view, get_phone, post_phone,
)
from routes_modeltools import (  # noqa: E402
    get_template_check, post_template_apply, get_samplers, _model_files,
    get_reupload, post_reupload_fetch, get_reclaim, post_reclaim_delete,
    get_scan_missing, get_model_metadata, _xray_fit_query, _xray_fit,
    get_model_xray, post_model_xray_apply, _xray_quants, get_model_xray_quants,
    get_hub_xray, get_model_diag, post_scan, post_scan_apply,
    post_scan_prune,
)
from routes_hub import (  # noqa: E402
    get_hub_progress, post_hub_search, post_hub_files, post_vram_predict,
    post_hub_download, post_hub_cancel, post_hub_pause, post_hub_resume,
    _register_download, post_hub_add,
)
from routes_vllm import (  # noqa: E402
    get_vllm_log, get_vllm_setup, get_vllm_schema, get_vllm_version,
    get_vllm_hub_progress, post_vllm_load, post_vllm_unload, post_vllm_setup_install,
    post_vllm_save, post_vllm_update, post_vllm_hub_search, post_vllm_hub_info,
    post_vllm_hub_download, post_vllm_hub_register, post_vllm_delete,
)
from routes_npu import (  # noqa: E402
    get_npu_probe, get_npu_schema, post_npu_add,
)
from routes_cpu import (  # noqa: E402
    get_cpu_schema, post_cpu_add,
)
import routes_cpu  # noqa: E402,F401 - tests patch routes.routes_cpu.cpu_registry
from routes_clients import (  # noqa: E402
    _truthy, _retrieval_kind, _resolve_model_row, _llama_client_endpoint,
    post_client_config, _resolve_agent_request, post_agent_config, post_agent_apply,
)
from routes_claude import (  # noqa: E402
    _claude_cli, _claude_ctx, _claude_assess, get_claude_check,
    post_claude_pick_folder, post_claude_launch,
)
from routes_wiki import (  # noqa: E402
    get_wiki_docs, get_wiki_doc, get_wiki_profiles, get_wiki_preview,
    post_wiki_doc, post_wiki_doc_delete, post_wiki_profile, post_wiki_profile_delete,
    post_wiki_active, post_wiki_export,
)
from routes_lifecycle import (  # noqa: E402
    _backend_for, post_model_load, post_model_unload, post_model_save,
    post_model_delete, post_model_unregister, post_save, post_model_vision,
    post_load, post_unload, _router_loaded_ids, post_unload_all,
)
from routes_slots import (  # noqa: E402
    _slots_on, _installs, pinned_bin, _slotted,
    _stop_procs, post_model_build, _slot_role, _slot_load,
    _slot_error, get_slots, _slots_state, post_slots_apply,
    get_slots_plan, post_slots_main,
)
from routes_presets import (  # noqa: E402
    get_presets, post_autotune_recommend, post_autotune_refine, post_presets_save,
    post_presets_delete, post_presets_bind, post_presets_apply, post_profiles_save,
    post_profiles_delete, _wait_router, post_profiles_launch, post_profiles_export,
    get_recipes_gallery, _known_knobs, _recipe_knobs, _start_recipe_download,
    post_profiles_import,
)
from routes_engines import (  # noqa: E402
    post_engine_switch, _post_engine_switch_locked, _activate_prebuilt, _protected_installs,
    _prebuilt_latest, _build_num, get_engine_prebuilt, get_engine_prebuilt_status,
    post_engine_prebuilt_install, post_engine_prebuilt_cancel, post_engine_prebuilt_use, _pr_installs,
    get_prtry, _ab_lease, post_prtry_ab, post_prtry_look,
    post_prtry_build, post_prtry_cancel, post_prtry_remove,
)
from routes_speech import (  # noqa: E402
    _openai_err, _speak, post_audio_speech, post_tts_speak,
    _stt_models, _transcribe, post_audio_transcriptions, _mic_audio,
    post_stt_transcribe, post_stt_talk, phone_talk, get_stt_status,
    get_tts_status, post_tts_get, post_tts_voice, post_tts_voice_delete,
)
from routes_elastic import (  # noqa: E402
    _el_slot_save, _el_layout, _el_placed, _el_record,
    _el_ini, _el_llamacpp, _el_pending, _el_with_room,
    _el_room, _el_spelt, _el_user_settings, _el_step_settings,
    _el_gpus, _el_snapshot, _el_measured, _el_models,
    _el_at, _el_kv_mib, _el_save, _el_swap,
    _el_measure, _el_restore, _el_drop, _el_giveup,
    _el_tidy, get_elastic, post_elastic_grow,
)
from routes_arena import (  # noqa: E402
    _arena_models, _gpu_short_names, get_arena, post_arena_pair,
    _ensure_loaded, post_arena_answer, post_arena_vote, post_arena_reset,
)
from routes_proving import (  # noqa: E402
    _proving_ask, _proving_release, get_proving, post_proving_run,
    post_proving_cancel, _last_activity, post_proving_schedule,
)
from routes_batch import (  # noqa: E402
    _batch_busy, _batch_send, _batch_ensure, _batch_auth,
    _oai, _tail_id, post_v1_files, get_v1_files,
    get_v1_file_item, delete_v1_file, post_v1_batches, get_v1_batches,
    get_v1_batch_item, post_v1_batch_cancel, _panel_batch, get_batch_state,
    post_batch_run, post_batch_cancel, post_batch_remove, get_batch_file,
)


# ---------- router calls and model lifecycle helpers ----------
def _post_openai(oai_body, stream=False, base=None, send_key=True):
    """POST a body to an OpenAI chat endpoint (the router's, or `base`).
    Non-stream: (status, dict). Stream: (status, open response to iterate)."""
    url = (base or router_base()) + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    key = network_policy.effective_key(cfg()) if send_key else ""
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url, data=json.dumps(oai_body).encode(),
                                 method="POST", headers=headers)
    if stream:
        try:
            resp = urllib.request.urlopen(req, timeout=600)
            return resp.status, resp
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read().decode())
            except Exception:
                return e.code, {"error": str(e)}
        except Exception as e:
            return 599, {"error": str(e)}
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {"error": str(e)}
    except Exception as e:
        return 599, {"error": str(e)}


def _router_openai(oai_body, stream=False, base=None):
    """The one place an OpenAI-shaped request picks its upstream: "npu:<tag>"
    models go to the FastFlowLM server, "cpu:<id>" models to the CPU engine's
    llama-server (both loopback, no router key); everything else to the router,
    or `base` (a process slot's). Callers (/v1/chat/completions, the Anthropic
    shim, both stream paths) are unchanged."""
    model = oai_body.get("model") if isinstance(oai_body, dict) else None
    if cpu_ctl.is_cpu(model):
        if not cpu_mgr().is_ready(model):
            return 503, {"error": {"message": f"CPU model {model} is not loaded; load it first",
                                   "type": "service_unavailable"}}
        port = int(cfg().get("cpu_port") or cpu_ctl.DEFAULT_PORT)
        status, out = _post_openai(oai_body, stream, f"http://127.0.0.1:{port}", send_key=False)
        return _engine_reply(status, out, stream, model)
    if not npu_proxy.is_npu(model):
        return _post_openai(oai_body, stream, base)
    if not npu_mgr().is_ready(model):
        return 503, {"error": {"message": f"NPU model {model} is not loaded; load it first",
                               "type": "service_unavailable"}}
    npu_base, fwd = npu_proxy.target(cfg(), oai_body)
    status, out = _post_openai(fwd, stream, npu_base, send_key=False)
    return _engine_reply(status, out, stream, model)


def _engine_reply(status, out, stream, model):
    """A process engine's reply as the caller sees it: `model` set back to the
    public id (JSON and SSE) and token counts recorded for stats."""
    if status >= 400:
        return status, out
    record = stats.TRACKER.record_usage
    if stream:
        return status, npu_proxy.StreamRewriter(out, model, record)
    usage = npu_proxy.usage_of(out)
    if usage:
        try:
            record(model, *usage)
        except Exception:
            pass                       # stats must never break a response
    return status, npu_proxy.rewrite_json(out, model)


def _apply_knobs_and_reload(mid, clean):
    """Write knobs to models.ini, then make the router pick them up. A loaded
    model has to be unloaded first - llama.cpp reads args at load time.
    /models/unload only signals the process, so wait for it to stop: then the
    reload never sees it running, whatever this router build does with a
    running model's changed preset. On a pool the slot manager unloads it, so
    the per-GPU books stay right. Returns whether it had been running."""
    config.set_keys(mid, clean)
    return _reload_preset(mid)


def _reload_preset(mid):
    """Make the router pick up mid's models.ini section as it is now: unload
    it first when it's running, then reload_presets(). Whether it had been running."""
    running = (_model_status(mid) or {}).get("value") in slotctl.RUNNING
    if running:
        _unload_and_wait(mid)
    reload_presets()
    return running


def _unload_and_wait(mid):
    """(status, body) once mid has stopped. On a pool, or for a model in its own
    process, the slot manager does it (it keeps the per-GPU books); otherwise
    /models/unload, which only signals the process, then a wait."""
    if _slots_on() or PROCS.has(mid):
        return SLOTS.unload(mid)
    code, out = router("/models/unload", "POST", {"model": mid})
    if code != 200:
        return code, {"ok": False, "error": _router_error(out, "unload failed")}
    _wait_status(mid, lambda s: s.get("value") not in slotctl.RUNNING + ("loading",),
                 slotctl.UNLOAD_TIMEOUT_S)
    return 200, {"ok": True}


_sleep = time.sleep


def _model_status(mid):
    """mid's status: its own process's if it has one, else the router's; {} if
    the router doesn't list it, None if it isn't answering."""
    p = PROCS.status().get(mid)
    if p:
        return slotctl.proc_status(p)
    st, data = router("/models")
    if st != 200 or not isinstance(data, dict):
        return None
    return next((m.get("status") or {} for m in data.get("data", [])
                 if m.get("id") == mid), {})


def _wait_status(mid, done, timeout):
    """Poll once a second until done(status); that status, or None on timeout."""
    for _ in range(timeout):
        s = _model_status(mid)
        if s is not None and done(s):
            return s
        _sleep(1)
    return None


def _router_error(res, default):
    e = res.get("error") if isinstance(res, dict) else None
    if isinstance(e, dict):
        e = e.get("message")
    return e or default


def _load_and_wait(mid, role):
    """Load mid and return once it serves; RuntimeError says why it didn't.
    /models/load only starts a load - a request sent before it finishes would
    measure a model that's still loading."""
    if _slotted(mid):
        status, out = SLOTS.load(mid, role, False, wait=True)
        if status != 200:
            raise RuntimeError(_slot_error(out) or "load failed")
        return
    _stop_procs()
    code, res = router("/models/load", "POST", {"model": mid})
    if code >= 400:
        raise RuntimeError(_router_error(res, "load failed"))
    s = _wait_status(mid, lambda s: s.get("failed") or s.get("value") in slotctl.RUNNING,
                     slotctl.LOAD_TIMEOUT_S)
    if s is None:
        raise RuntimeError(f"still loading after {slotctl.LOAD_TIMEOUT_S} s")
    if s.get("failed"):
        raise RuntimeError(f"the router reports the load failed (exit code "
                           f"{s.get('exit_code', '?')}); see the router log")


def _clean_settings(updates):
    """Normalize a knob map from the UI: blank means 'unset this key'."""
    clean = {}
    for k, v in (updates or {}).items():
        v = ("" if v is None else str(v)).strip()
        clean[k] = None if v == "" else v
    return clean


def _contrary_spellings(keys, engine=None):
    """{key: spellings of the same llama.cpp switch with the other polarity}
    for the bool knobs among `keys`. llama.cpp reads `no-X = v` as `X = !v`, so
    writing `mmproj-auto` beside a section's `no-mmproj` (or `no-mmproj` beside
    `mmproj-auto`) leaves a contradictory pair. Positive synonyms such as
    embedding/embeddings are the same polarity and are not included. Empty when
    the schema can't be read: callers then write as before."""
    keys = set(keys)
    if not keys:
        return {}
    try:
        sch = schema(engine)
    except Exception:
        return {}
    out = {}
    for g in (sch or {}).get("groups") or []:
        for k in g.get("knobs") or []:
            if k.get("type") != "bool" or k["key"].startswith("no-"):
                continue
            aliases = k.get("aliases") or [k["key"]]
            for w in keys.intersection(aliases):
                neg = w.startswith("no-")
                out[w] = [a for a in aliases if a.startswith("no-") != neg]
    return out


def _persist_scanned_entries(entries):
    """Persist scanner fields and reconcile only LlamaForge-owned MTP keys."""
    existing = config.read_sections()
    parked = config.vision_parked()
    for e in entries:
        mmproj = e.get("mmproj") or None
        if e["id"] in parked:                 # vision turned off: keep it off
            config.repark_vision(e["id"], mmproj)
            mmproj = None
        keys = {
            "model": e["model"],
            "mmproj": mmproj,
            "embeddings": "true" if e.get("embeddings") else None,
        }
        if e.get("reranking"):                # set when found, never cleared by a rescan
            keys["reranking"] = "true"
        desired_mtp = {
            "spec-draft-model": e.get("draft_model"),
            "spec-type": "draft-mtp" if e.get("draft_mtp") else None,
        }
        keys.update(config.reconcile_mtp_autowire(
            e["id"], existing.get(e["id"]), desired_mtp))
        config.set_keys(e["id"], keys)
    return entries


def _reconcile_preset_binding(mid, preset, engine=None):
    """Apply only preset defaults LlamaForge still owns for one model.

    A section value is user-owned when it predates the binding or differs from
    the last materialized snapshot.  Such values are never changed or removed.
    Returns the delta written to models.ini.
    """
    engine = engine or cfg().get("active_engine", "llamacpp")
    desired = {key: value for key, value in _clean_settings(preset).items()
               if value is not None}
    previous = config.get_binding_snapshot(mid, engine)
    path = config.ini_path(engine)
    current = config.read_sections(path).get(mid, {})
    updates, owned = {}, {}

    for key, old_value in previous.items():
        if current.get(key) != old_value:
            continue                    # edited or deleted manually: relinquish it
        if key not in desired:
            updates[key] = None
            continue
        new_value = desired[key]
        owned[key] = new_value
        if new_value != old_value:
            updates[key] = new_value

    # a section's no-mmproj is the user's value for mmproj-auto: leave it be
    contrary = _contrary_spellings(k for k in desired if k not in previous and k not in current)
    for key, new_value in desired.items():
        if key in previous:
            continue
        if any(a in current for a in contrary.get(key, ())):
            continue
        if key not in current:
            updates[key] = new_value
            owned[key] = new_value

    if updates:
        if engine == cfg().get("active_engine", "llamacpp"):
            _apply_knobs_and_reload(mid, updates)
        else:
            config.set_keys(mid, updates, path)
    config.set_binding_snapshot(mid, owned, engine)
    return updates


def _register_ggufs_beside(paths):
    """Add scanner-derived entries to models.ini and reload the router."""
    entries = _persist_scanned_entries(scanner.build_entries(paths))
    config.apply_ctx_defaults()
    reload_presets()
    return entries


_HF_REPO = re.compile(r"[\w.-]+/[\w.-]+")


DOWNLOADS.on_done = _register_download


# Keys the dashboard may set through /api/config, with a validator each.
#
# This is an allowlist rather than a blanket `cfg.update(body)` because the
# panel is reachable by any page in the user's browser: an unfiltered merge let
# a request set `server_bin`, which argspec then executes as `<server_bin>
# --help` on the next /api/schema. Paths that name a program or a directory the
# backend reads (server_bin, llama_src, build_dir, models_ini, wiki_dir,
# docs_dir) are deliberately absent - those belong to bootstrap and config.json,
# not to the browser. Keys with their own route (presets, cmake_flags,
# router_host/router_api_key) are absent for the same reason: those routes carry
# extra behaviour this one must not bypass.
def _v_bool(v):  return bool(v) if isinstance(v, bool) else None
def _v_str(v):   return v if isinstance(v, str) else None
def _v_port(v):  return v if isinstance(v, int) and 1 <= v <= 65535 else None
def _v_mode(v):  return v if v in ("lite", "advanced") else None
def _v_theme(v): return v if v in ("", "light", "dark") else None
def _v_skin(v): return v if v in ("", "stowage", "hearth", "classic") else None
def _v_dirs(v):
    return v if isinstance(v, list) and all(isinstance(x, str) for x in v) else None
def _v_int(lo, hi):
    return lambda v: v if isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi else None

def _v_bandwidths(v):
    """{vram_bw,ram_bw,disk_bw} -> GB/s. Only those keys, each a positive number.
    An empty dict is valid and clears all overrides (back to presets/defaults)."""
    if not isinstance(v, dict):
        return None
    out = {}
    for k in ("vram_bw", "ram_bw", "disk_bw"):
        if k in v and v[k] is not None:
            n = v[k]
            if isinstance(n, bool) or not isinstance(n, (int, float)) or n <= 0:
                return None
            out[k] = float(n)
    return out


CONFIG_WRITABLE = {
    "ui_mode":                 _v_mode,
    "theme":                   _v_theme,
    "cvd":                     _v_bool,
    "skin":                    _v_skin,
    "onboarded":               _v_bool,
    "auto_load_model":         _v_str,
    "wsl_distro":              _v_str,
    "vllm_port":               _v_port,
    "npu_port":                _v_port,
    "cpu_port":                _v_port,
    "flm_bin":                 _v_str,
    "model_dirs":              _v_dirs,
    "anthropic_default_model": _v_str,
    "anthropic_shim_enabled":  _v_bool,
    "vram_bandwidths":         _v_bandwidths,
    "vram_predict_enabled":    _v_bool,
    "multi_model":             _v_bool,
    "slot_cap":                _v_int(slots.CAP_MIN, slots.CAP_MAX),
    "slot_headroom_mib":       _v_int(0, 32768),
    "slot_autoload":           _v_bool,
    "game_mode":               _v_bool,
    "game_mode_keep":          _v_dirs,     # model ids that stay loaded
    "game_mode_games":         _v_dirs,     # extra game executables
    "game_mode_restore":       _v_bool,
    "elastic_vram":            _v_bool,
    "elastic_grow":            _v_bool,
    "elastic_keep_conversation": _v_bool,
    "elastic_headroom_mib":    _v_int(512, 16384),
}
# what the router is started with: changing one restarts it (and unloads models)
_POOL_KEYS = ("multi_model", "slot_cap", "slot_autoload", "slot_headroom_mib")


def post_config(req):
    """Update user-facing settings. Unknown or ill-typed keys are refused and
    named in the response rather than silently dropped, so a UI change that
    needs a new key fails loudly instead of appearing to work."""
    accepted, rejected = {}, []
    for k, v in (req.body or {}).items():
        validator = CONFIG_WRITABLE.get(k)
        if validator is None:
            rejected.append(k)
            continue
        checked = validator(v)
        if checked is None:
            rejected.append(k)
            continue
        accepted[k] = checked
    if rejected and not accepted:
        raise ApiError(400, "not settable via /api/config: " + ", ".join(sorted(rejected)))
    c = config.update(accepted)
    out = {"ok": True, "config": _public_config(c), "applied": sorted(accepted)}
    if rejected:
        out["rejected"] = sorted(rejected)
    if any(k in accepted for k in _POOL_KEYS):
        with _ROUTER_LIFECYCLE_LOCK:
            restarted, err = _sync_router_pool(c)
        out["router"] = {"restarted": restarted, "error": err or ""}
    if accepted.get("multi_model") is False:
        SLOTS.unplace_all()                 # models.ini back the way the user wrote it
    return 200, out


def _active_server_bin(c=None):
    """Return the server binary path for the currently active engine."""
    c = c or cfg()
    if c.get("active_engine") == "ikllama":
        return c.get("ik_llama_server_bin", "")
    return c.get("server_bin", "")


def _router_pool(c, sbin):
    """router_ctl's pool for config `c` on binary `sbin` (None = single)."""
    return slots.router_pool(c, bool(sbin) and router_ctl.supports_no_autoload(sbin),
                             bool(sbin) and router_ctl.supports_models_memory_margin(sbin))


def _sync_router_pool(c):
    """Restart a running router whose pool isn't the one `c` asks for.
    (restarted, error). Callers hold _ROUTER_LIFECYCLE_LOCK."""
    sbin = _active_server_bin(c)
    if not sbin or not os.path.exists(sbin) or not router_ctl.is_running(c["router_port"]):
        return False, ""
    want = _router_pool(c, sbin)
    if want == router_ctl.running_pool(LOGDIR):
        return False, ""
    ok, err = router_ctl.restart(sbin, config.ini_path(), c["router_port"],
                                 c.get("router_host", "127.0.0.1"),
                                 c.get("router_api_key", ""), LOGDIR,
                                 c.get("router_local_key", ""), want,
                                 slot_save=_el_slot_save(c))
    return bool(ok), err


def reconcile_router_pool(wait_s=20):
    """Startup check: run.ps1 / run.sh start the router one-model-at-a-time;
    with multi_model on (or just turned off) restart it with the right pool,
    before anything is loaded. True when a restart was attempted."""
    c = cfg()
    if not c.get("multi_model"):
        SLOTS.unplace_all()             # turned off while LlamaForge was down
        if router_ctl.running_pool(LOGDIR) is None:
            return False                # single mode, single router: nothing to do
    deadline = time.monotonic() + wait_s   # the runner's router may still be binding
    while not router_ctl.is_running(c["router_port"]) and time.monotonic() < deadline:
        time.sleep(0.5)
    with _ROUTER_LIFECYCLE_LOCK:
        restarted, err = _sync_router_pool(cfg())
    if err:
        print(f"  WARNING: router restart for multi-model failed ({err})")
    return restarted or bool(err)


def reconcile_router_auth():
    """Startup check: restart a router that runs unkeyed or with a stale key.
    The runners leave an already-listening router alone, so without this an
    upgrade would keep the old open router until the next reboot. True when a
    restart was attempted."""
    c = cfg()
    if router_ctl.auth_state(c["router_port"],
                             network_policy.effective_key(c)) not in ("open", "mismatch"):
        return False
    sbin = _active_server_bin(c)
    if not sbin or not os.path.exists(sbin):
        return False
    with _ROUTER_LIFECYCLE_LOCK:
        ok, err = router_ctl.restart(sbin, config.ini_path(), c["router_port"],
                                     c.get("router_host", "127.0.0.1"),
                                     c.get("router_api_key", ""), LOGDIR,
                                     c.get("router_local_key", ""), _router_pool(c, sbin),
                                     slot_save=_el_slot_save(c))
    print("  router restarted with API-key auth" if ok
          else f"  WARNING: router auth restart failed ({err})")
    return True


def _record_server_bin(key, path):
    """Point `key` at the binary a finished build produced. Returns True if
    config.json changed.

    Only fills a gap or repairs a path that isn't there: bootstrap's pre-build
    guess (`bin/llama-server`) never exists on MSVC, so it gets corrected, while
    a path the user set deliberately - and that resolves - is left alone. This
    runs on a build thread, so it goes through config.update()'s lock rather
    than load/mutate/save.
    """
    current = (cfg().get(key) or "").strip()
    if current and os.path.exists(current):
        return False
    config.update({key: path})
    return True


# ============================================================ prebuilt engine
# Official ggml-org binaries: the no-compiler path (see prebuilt.py).

ENGINES_DIR = paths.data("engines", "llama.cpp")


PREBUILT = prebuilt.Installer(paths.data_root(), LOGDIR, on_installed=_activate_prebuilt)

PREBUILT.protected = _protected_installs
_PREBUILT_CACHE = {}            # channel -> (expires_at, result)
_PREBUILT_LOCK = threading.Lock()
PREBUILT_TTL, PREBUILT_FAIL_TTL = 900, 60


# ============================================================ try a llama.cpp PR
# Build ggml-org/llama.cpp PR #N into ENGINES_DIR as a pin target (see prtry.py).

PRTRY = prtry.PrBuilder(ENGINES_DIR, paths.data("engines", "prwork"), LOGDIR)


PRBENCH = prbench.ABRunner(os.path.join(LOGDIR, "prtry-ab.json"), lease=_ab_lease)


# =================================================================== the tables

def _embers(fn):
    """An embers.panel handler as a route: its Error becomes our ApiError."""
    def handler(req):
        try:
            return fn(req, cfg())
        except embers_panel.Error as e:
            raise ApiError(e.status, e.message)
    return handler

GET_ROUTES = {
    "/api/state":             get_state,
    "/api/schema":            get_schema,
    "/api/gpus":              get_gpus,
    "/api/phone":             get_phone,
    "/api/setup":             get_setup,
    "/api/build/info":        get_build_info,
    "/api/build/log":         get_build_log,
    "/api/engine/prebuilt":   get_engine_prebuilt,
    "/api/prtry":             get_prtry,
    "/api/engine/prebuilt/status": get_engine_prebuilt_status,
    "/api/hub/progress":      get_hub_progress,
    "/api/starters":          get_starters,
    "/api/router/log":        get_router_log,
    "/api/stats":             get_stats,
    "/api/rig":               get_rig,
    "/api/idle":              get_idle,
    "/api/service":           get_service,
    "/api/reclaim":           get_reclaim,
    "/api/template/check":    get_template_check,
    "/api/samplers":          get_samplers,
    "/api/reupload":          get_reupload,
    "/api/scan/missing":      get_scan_missing,
    "/api/network":           get_network,
    "/api/vllm/log":          get_vllm_log,
    "/api/vllm/setup":        get_vllm_setup,
    "/api/vllm/schema":       get_vllm_schema,
    "/api/npu/probe":         get_npu_probe,
    "/api/npu/schema":        get_npu_schema,
    "/api/cpu/schema":         get_cpu_schema,
    "/api/vllm/version":      get_vllm_version,
    "/api/vllm/hub/progress": get_vllm_hub_progress,
    "/api/feed":              get_feed,
    "/api/recipes/gallery":   get_recipes_gallery,
    "/api/app/update":        lambda req: (200, APP_UPDATE.progress()),
    "/api/model/metadata":    get_model_metadata,
    "/api/model/xray":        get_model_xray,
    "/api/model/xray/quants": get_model_xray_quants,
    "/api/hub/xray":          get_hub_xray,
    "/api/model/diag":        get_model_diag,
    "/api/presets":           get_presets,
    "/api/wiki/docs":         get_wiki_docs,
    "/api/wiki/doc":          get_wiki_doc,
    "/api/wiki/profiles":     get_wiki_profiles,
    "/api/wiki/preview":      get_wiki_preview,
    "/api/docs":              get_docs,
    "/api/docs/page":         get_docs_page,
    "/api/slots":             get_slots,
    "/api/slots/plan":        get_slots_plan,
    "/api/mcp/setup":         get_mcp_setup,
    "/api/pi/status":         get_pi_status,
    "/api/tts/status":        get_tts_status,
    "/api/stt/status":        get_stt_status,
    "/api/tts/progress":      lambda req: (200, TTS_DOWNLOADS.progress()),
    "/api/embers":            _embers(embers_panel.get_embers),
    "/api/embers/templates":  _embers(embers_panel.get_templates),
    "/api/embers/brief":      _embers(embers_panel.get_brief),
    "/api/embers/pages":      _embers(embers_panel.get_pages),
    "/api/embers/page":       _embers(embers_panel.get_page),
    "/api/embers/raw":        _embers(embers_panel.get_raw),
    "/api/embers/log":        _embers(embers_panel.get_log),
    "/api/claude/check":      get_claude_check,
}

POST_ROUTES = {
    "/api/idle":              post_idle,
    "/api/service":           post_service,
    "/v1/audio/speech":         post_audio_speech,
    "/v1/audio/transcriptions": post_audio_transcriptions,
    "/api/stt/transcribe":      post_stt_transcribe,
    "/api/stt/talk":            post_stt_talk,
    "/api/tts/speak":           post_tts_speak,
    "/api/tts/get":             post_tts_get,
    "/api/tts/voice":           post_tts_voice,
    "/api/tts/voice/delete":    post_tts_voice_delete,
    "/api/client/config":       post_client_config,
    # engine-agnostic (dispatch on the model's backend)
    "/api/models/load":         post_model_load,
    "/api/npu/add":             post_npu_add,
    "/api/cpu/add":             post_cpu_add,
    "/api/models/unload":       post_model_unload,
    "/api/models/save":         post_model_save,
    "/api/model/xray/apply":    post_model_xray_apply,
    "/api/models/delete":       post_model_delete,
    "/api/models/unregister":   post_model_unregister,
    # llama.cpp-specific aliases
    "/api/save":                post_save,
    "/api/model/vision":        post_model_vision,
    "/api/load":                post_load,
    "/api/unload":              post_unload,
    "/api/unload_all":          post_unload_all,
    "/api/autotune/recommend":  post_autotune_recommend,
    "/api/autotune/refine":     post_autotune_refine,
    "/api/presets/save":        post_presets_save,
    "/api/presets/bind":        post_presets_bind,
    "/api/presets/delete":      post_presets_delete,
    "/api/presets/apply":       post_presets_apply,
    "/api/profiles/save":       post_profiles_save,
    "/api/profiles/delete":     post_profiles_delete,
    "/api/profiles/launch":     post_profiles_launch,
    "/api/profiles/export":     post_profiles_export,
    "/api/profiles/import":     post_profiles_import,
    "/api/build/start":         post_build_start,
    "/api/setup/install":       post_setup_install,
    "/api/pi/install":          post_pi_install,
    "/api/pi/remove":           post_pi_remove,
    "/api/scan":                post_scan,
    "/api/scan/apply":          post_scan_apply,
    "/api/scan/prune":          post_scan_prune,
    "/api/reclaim/delete":      post_reclaim_delete,
    "/api/template/apply":      post_template_apply,
    "/api/reupload/fetch":      post_reupload_fetch,
    "/api/hub/search":          post_hub_search,
    "/api/app/update":          post_app_update,
    "/api/app/restart":         post_app_restart,
    "/api/hub/files":           post_hub_files,
    "/api/vram/predict":        post_vram_predict,
    "/api/hub/download":        post_hub_download,
    "/api/hub/cancel":          post_hub_cancel,
    "/api/hub/pause":           post_hub_pause,
    "/api/hub/resume":          post_hub_resume,
    "/api/hub/add":             post_hub_add,
    "/api/stats/reset":         post_stats_reset,
    "/api/config":              post_config,
    "/api/phone":               post_phone,
    "/api/network":             post_network,
    "/api/engine/switch":       post_engine_switch,
    "/api/engine/prebuilt/install": post_engine_prebuilt_install,
    "/api/engine/prebuilt/cancel":  post_engine_prebuilt_cancel,
    "/api/engine/prebuilt/use":     post_engine_prebuilt_use,
    "/api/prtry/look":              post_prtry_look,
    "/api/prtry/build":             post_prtry_build,
    "/api/prtry/cancel":            post_prtry_cancel,
    "/api/prtry/remove":            post_prtry_remove,
    "/api/prtry/ab":                post_prtry_ab,
    "/api/vllm/load":           post_vllm_load,
    "/api/vllm/unload":         post_vllm_unload,
    "/api/vllm/setup/install":  post_vllm_setup_install,
    "/api/vllm/save":           post_vllm_save,
    "/api/vllm/update":         post_vllm_update,
    "/api/vllm/hub/search":     post_vllm_hub_search,
    "/api/vllm/hub/info":       post_vllm_hub_info,
    "/api/vllm/hub/download":   post_vllm_hub_download,
    "/api/vllm/hub/register":   post_vllm_hub_register,
    "/api/vllm/delete":         post_vllm_delete,
    "/v1/messages/count_tokens": post_count_tokens,
    "/api/agent/config":        post_agent_config,
    "/api/agent/apply":         post_agent_apply,
    "/api/claude/pick-folder":  post_claude_pick_folder,
    "/api/claude/launch":       post_claude_launch,
    "/api/wiki/doc":            post_wiki_doc,
    "/api/wiki/doc/delete":     post_wiki_doc_delete,
    "/api/wiki/profile":        post_wiki_profile,
    "/api/wiki/profile/delete": post_wiki_profile_delete,
    "/api/wiki/active":         post_wiki_active,
    "/api/wiki/export":         post_wiki_export,
    "/api/slots/main":          post_slots_main,
    "/api/slots/apply":         post_slots_apply,
    "/api/model/build":         post_model_build,
    "/api/embers/create":       _embers(embers_panel.post_create),
    "/api/embers/update":       _embers(embers_panel.post_update),
    "/api/embers/delete":       _embers(embers_panel.post_delete),
    "/api/embers/run":          _embers(embers_panel.post_run),
    "/api/embers/cancel":       _embers(embers_panel.post_cancel),
    "/api/embers/folder":       _embers(embers_panel.post_folder),
    "/api/embers/ask":          _embers(embers_panel.post_ask),
    "/api/embers/forge":        _embers(embers_panel.post_forge),
    "/api/embers/push/test":    _embers(embers_panel.post_push_test),
}


# Built last: backends.Registry captures this module as its dependency bundle,
# so every helper it reaches for must already be defined.
REGISTRY = backends.Registry(sys.modules[__name__])
SLOTS = slotctl.SlotManager(sys.modules[__name__], paths.data("footprints.json"))
# Models pinned to another build, each in its own llama-server. Adopting the
# ones a previous panel left running is server.main()'s job (PROCS.reconcile()).
PROCS = slotproc.Manager(LOGDIR)


def _proc_endpoints():
    """{model: endpoint} of the process slots that are up, for the stats poller."""
    return {mid: s["endpoint"] for mid, s in PROCS.status().items() if s.get("state") == "ready"}


stats.TRACKER.proc_source = _proc_endpoints


def _game_loaded():
    """Router models plus process-slot models that are up."""
    loaded = _router_loaded_ids()
    return loaded + [m for m in PROCS.status() if m not in loaded]


def _game_unload(mid):
    status, res = post_unload(Req({"model": mid}))
    return status == 200 and res.get("success", True) is not False


def _game_load(mid):
    status, _ = post_load(Req({"model": mid}))
    return status == 200


# Game mode: server.main() starts its loop; it only looks at processes while on.
GAMEMODE = gamemode.GameMode(cfg, gamemode.detect, _game_loaded, _game_unload, _game_load)


# ---- Router watchdog (watchdog.py): bring a crashed router back ---------------
def _watchdog_restart():
    """Start the router again, or None when another lifecycle change holds the
    lock (it's the one restarting) or the router turns out to be listening."""
    if not _ROUTER_LIFECYCLE_LOCK.acquire(blocking=False):
        return None
    try:
        c = cfg()
        if router_ctl.is_running(c["router_port"]):
            return None
        sbin = _active_server_bin(c)
        print("  router is down; restarting it (watchdog)")
        return router_ctl.start(sbin, config.ini_path(), c["router_port"],
                                c.get("router_host", "127.0.0.1"),
                                c.get("router_api_key", ""), LOGDIR,
                                c.get("router_local_key", ""), _router_pool(c, sbin),
                                slot_save=_el_slot_save(c))
    finally:
        _ROUTER_LIFECYCLE_LOCK.release()


def _watchdog_verdict():
    """Why the router keeps dying, from the end of its own log."""
    return diag.diagnose("".join(_tail_file(os.path.join(LOGDIR, "router.err.log"), 80)))


WATCHDOG = watchdog.Watchdog(lambda: cfg().get("router_watchdog", True),
                             lambda: watchdog.tcp_probe(cfg()["router_port"]),
                             _watchdog_restart, _watchdog_verdict)


# ---- Elastic VRAM (elastic.py plans, slotkeep.py keeps the conversation) -----
#
# Concurrency: every helper below that touches models.ini or elastic_placed runs
# with ELASTIC._run held - tick() holds it around tidy() and every swap, and
# grow_now() holds it around its swap. A swap unloads the model and loads it
# again; tidy() would read the model as "not loaded" in between and put the
# user's keys back under it, but it can't run then: it only runs inside tick().

ELASTIC_DIR = router_ctl.slot_save_dir(LOGDIR)
_EL_LAYOUTS = {}


class _ElasticIO:
    """The controller's view of the world. Methods look the helpers up on
    every call, so tests can patch them on this module."""
    def snapshot(self):           return _el_snapshot()
    def models(self, gpus):       return _el_models(gpus)
    def game_active(self):        return bool(GAMEMODE.status().get("active"))
    def tidy(self):               return _el_tidy()
    def save(self, mid):          return _el_save(mid)
    def swap(self, mid, step, room=None): return _el_swap(mid, step, room)
    def restore(self, mid, h):    return _el_restore(mid, h)
    def drop(self, h):            return _el_drop(h)
    def giveup(self, mid):        return _el_giveup(mid)


# Elastic VRAM: server.main() starts its loop; idle unless elastic_vram is on.
ELASTIC = elastic.Elastic(cfg, _ElasticIO())


# The route tables are built above this section and hold the functions
# themselves, so these two join them here.
GET_ROUTES["/api/elastic"] = get_elastic
POST_ROUTES["/api/elastic/grow"] = post_elastic_grow
GET_ROUTES["/api/prices"] = get_prices
POST_ROUTES["/api/prices/refresh"] = post_prices_refresh
POST_ROUTES["/api/prices/settings"] = post_prices_settings
FORGE = forge_panel.Panel(sys.modules[__name__])
FORGE.register(GET_ROUTES, POST_ROUTES)
embers_panel.MAIN_FN = lambda: SLOTS._main()   # Ask lists the pool's main model first


class EmbersPool:
    """The pool as the embers scheduler may use it: worker loads beside the
    user's models, never an eviction, never a role change."""

    def active(self):
        return _slots_on()

    def plan(self, mid):
        return SLOTS.plan(mid, "worker")

    def load(self, mid):
        return SLOTS.load(mid, "worker", False, wait=True, keep_role=True)

    def unload(self, mid):
        return SLOTS.unload(mid)

    def touch(self, mid):
        SLOTS.touch(mid)

    def main(self):
        return SLOTS._main()

    def own_build(self, mid):
        """Embers go through the router; a model in its own process isn't there."""
        sbin, err = pinned_bin(mid)
        if err:
            return f"{mid} is pinned to a build that can't be used: {err}"
        if sbin:
            return (f"{mid} runs on its own build, outside the router embers use; "
                    f"pick another model for this ember, or set {mid} back to the "
                    f"router's build")
        return ""


# ---------------------------------------------------------------- arena
_ARENA_RNG = __import__("random").SystemRandom()
_ARENA_LOADED = set()       # models a round loaded itself: the next round may unload them


# ---------------------------------------------------------------- proving ground


PROVING = proving.Runner(_proving_ask, _ensure_loaded, _proving_release)


TONIGHT = proving.Scheduler(PROVING, _arena_models, _last_activity)


GET_ROUTES["/api/arena"] = get_arena
POST_ROUTES["/api/arena/pair"] = post_arena_pair
POST_ROUTES["/api/arena/answer"] = post_arena_answer
POST_ROUTES["/api/arena/vote"] = post_arena_vote
POST_ROUTES["/api/arena/reset"] = post_arena_reset
GET_ROUTES["/api/proving"] = get_proving
POST_ROUTES["/api/proving/run"] = post_proving_run
POST_ROUTES["/api/proving/cancel"] = post_proving_cancel
POST_ROUTES["/api/proving/schedule"] = post_proving_schedule


# ---------------------------------------------------------------- local Batch API
# OpenAI's /v1/files + /v1/batches, run against the router one request at a time
# (see batchrun). Same auth as /v1/chat/completions. Nothing records who asked.
BATCH_DIR = paths.data("batches")


BATCHES = batchrun.Runner(batchrun.Store(BATCH_DIR), _batch_send, _batch_ensure,
                          _batch_busy, _last_activity)


GET_ROUTES["/api/batch/state"] = get_batch_state
GET_ROUTES["/api/batch/file"] = get_batch_file
POST_ROUTES["/api/batch/run"] = post_batch_run
POST_ROUTES["/api/batch/cancel"] = post_batch_cancel
POST_ROUTES["/api/batch/remove"] = post_batch_remove
GET_ROUTES["/v1/files"] = get_v1_files
GET_ROUTES["/v1/batches"] = get_v1_batches
POST_ROUTES["/v1/files"] = post_v1_files
POST_ROUTES["/v1/batches"] = post_v1_batches
# /v1/files/<id>[/content], /v1/batches/<id>[/cancel]: matched by prefix in server.py
GET_PREFIX_ROUTES = {"/v1/files/": get_v1_file_item, "/v1/batches/": get_v1_batch_item}
POST_PREFIX_ROUTES = {"/v1/batches/": post_v1_batch_cancel}
DELETE_PREFIX_ROUTES = {"/v1/files/": delete_v1_file}       # the only DELETE the panel has
