"""CPU engine: one GGUF in its own llama-server, on the CPU only.

`-dev none -ngl 0` keeps every tensor and every batch off the GPUs (a CUDA
build with only -ngl 0 still pushes prompt batches to the GPU), so it costs no
VRAM and can run beside the GPU router. Defaults pin a quarter of the logical
CPUs to the upper half at low priority: decoding is RAM-bandwidth-bound, so
more threads barely help and would steal cores from the GPU feeders.

Row ids are "cpu:<models.ini id>". Lifecycle is engine_proc.ProcManager.
Pure stdlib."""
import os, re

import engine_proc
import procs, slotproc  # noqa: F401 - tests patch cpu_ctl.procs / cpu_ctl.slotproc

PREFIX = "cpu:"
DEFAULT_PORT = 8083
CACHE_TYPES = ("f16", "q8_0", "q4_0")
PRIOS = ("-1", "0", "1", "2")          # llama-server: low, normal, medium, high
_INT_RE = re.compile(r"^[0-9]{1,7}$")
_RANGE_RE = re.compile(r"^([0-9]{1,3})-([0-9]{1,3})$")

# key -> (type, group, description, options). Model, host, port and device are
# managed by the engine, never user knobs.
KNOBS = {
    "threads":       ("int", "CPU", "Threads used for generation.", None),
    "threads-batch": ("int", "CPU", "Threads used for prompt processing (blank = same as threads).", None),
    "cpu-range":     ("range", "CPU", "Pin to logical CPUs lo-hi, e.g. 8-15.", None),
    "prio":          ("choice", "CPU", "OS priority: -1 low, 0 normal, 1 medium, 2 high.", PRIOS),
    "ctx-size":      ("int", "Context", "Context length in tokens.", None),
    "cache-type-k":  ("choice", "Context", "KV cache type for K.", CACHE_TYPES),
    "cache-type-v":  ("choice", "Context", "KV cache type for V.", CACHE_TYPES),
}


def is_cpu(model):
    return isinstance(model, str) and model.startswith(PREFIX)


def default_settings(n=None):
    """Knob defaults for a machine with `n` logical CPUs (os.cpu_count())."""
    n = int(n or os.cpu_count() or 4)
    out = {"threads": str(max(1, n // 4))}
    if n >= 2:
        out["cpu-range"] = f"{n // 2}-{n - 1}"
    out.update({"prio": "-1", "ctx-size": "8192"})
    return out


def effective(settings, n=None):
    """Defaults overlaid with the user's non-empty settings."""
    out = default_settings(n)
    for k, v in (settings or {}).items():
        if str(v).strip():
            out[str(k)] = str(v).strip()
    return out


def schema(n=None):
    defaults = default_settings(n)
    groups = {}
    for key, (typ, group, desc, opts) in KNOBS.items():
        knob = {"key": key, "aliases": [key], "type": "str" if typ == "range" else typ,
                "desc": desc, "options": list(opts) if opts else [],
                "default": defaults.get(key, "")}
        groups.setdefault(group, []).append(knob)
    out = [{"name": n_, "knobs": ks} for n_, ks in groups.items()]
    return {"groups": out, "count": sum(len(g["knobs"]) for g in out)}


def _valid(spec, v):
    typ, opts = spec[0], spec[3]
    if typ == "int":
        return bool(_INT_RE.match(v))
    if typ == "choice":
        return v in opts
    if typ == "range":
        m = _RANGE_RE.match(v)
        return bool(m) and int(m.group(1)) <= int(m.group(2))
    return False


def settings_to_flags(settings):
    """{knob: value} -> argv list. Unknown keys and invalid values are dropped
    (the request body is untrusted); elements are never joined into a string."""
    parts = []
    for k, v in (settings or {}).items():
        k, v = str(k).strip(), str(v).strip()
        spec = KNOBS.get(k)
        if spec and v and _valid(spec, v):
            parts.extend([f"--{k}", v])
    return parts


def build_argv(server_bin, gguf_path, model_id, port, flags):
    return [server_bin, "-m", gguf_path, "-dev", "none", "-ngl", "0",
            "--alias", model_id, "--host", "127.0.0.1", "--port", str(int(port)),
            *(flags or [])]


class Manager(engine_proc.ProcManager):
    NAME = "cpu"
    LABEL = "llama-server"
    READY_PATH = "/health"
    DEFAULT_IMAGE = "llama-server"
    MISSING = "llama-server not found: set server_bin (Setup tab) or build llama.cpp first"
    BUSY = "a CPU model is already running (stop it first)"

    def __init__(self, server_bin, port, logdir):
        super().__init__(server_bin, port, logdir, "llama-server")

    def _argv(self, model_id, gguf_path, flags):
        return build_argv(self.binary, gguf_path, model_id, self.port, flags)

    def _looks_right(self, image, expected):
        return procs.is_llama(image)
