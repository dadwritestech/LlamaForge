"""FastFlowLM process manager: one `flm serve <tag>` at a time, native (no WSL).

FLM serves one LLM per server and has no /health, so readiness is a 200 from
/v1/models. The process lifecycle (record in logs/npu.json, image-checked stop,
adoption after a panel restart) lives in engine_proc.ProcManager; this module
adds FLM's knobs and argv. Pure stdlib."""
import re

import engine_proc, npu_probe
import procs, slotproc  # noqa: F401 - tests patch npu_ctl.procs / npu_ctl.slotproc

NPU_PMODES = ("powersaver", "balanced", "performance", "turbo")     # confirm in M0
_INT_RE = re.compile(r"^[0-9]{1,7}$")

# key -> (type, group, description, options). Host/port/socket/quiet are managed
# by the manager, never user knobs.
KNOBS = {
    "pmode":             ("choice", "Performance", "NPU power mode.", NPU_PMODES),
    "ctx-len":           ("int", "Context", "Context length in tokens.", None),
    "q-len":             ("int", "Context", "Query length in tokens.", None),
    "prefill-chunk-len": ("int", "Context", "Prefill chunk length in tokens.", None),
    "prefix-cache-mb":   ("int", "Cache", "Prefix cache size in MB.", None),
}


def schema():
    groups = {}
    for key, (typ, group, desc, opts) in KNOBS.items():
        knob = {"key": key, "aliases": [key], "type": typ, "desc": desc,
                "options": list(opts) if opts else [], "default": ""}
        groups.setdefault(group, []).append(knob)
    out = [{"name": n, "knobs": ks} for n, ks in groups.items()]
    return {"groups": out, "count": sum(len(g["knobs"]) for g in out)}


def settings_to_flags(settings):
    """{knob: value} -> argv list. Unknown keys and invalid values are dropped
    (the request body is untrusted); elements are never joined into a string."""
    parts = []
    for k, v in (settings or {}).items():
        k, v = str(k).strip(), str(v).strip()
        spec = KNOBS.get(k)
        if not spec:
            continue
        if spec[0] == "int" and _INT_RE.match(v):
            parts.extend([f"--{k}", v])
        elif spec[0] == "choice" and v in spec[3]:
            parts.extend([f"--{k}", v])
    return parts


def build_argv(flm_bin, tag, port, flags):
    # A .py stand-in (tools/fake_flm, CPU dev box) runs through the interpreter.
    return [*npu_probe.flm_argv(flm_bin), "serve", tag, "--host", "127.0.0.1",
            "--port", str(int(port)), "--quiet", *(flags or [])]


class Manager(engine_proc.ProcManager):
    """`flm serve <tag>`; FLM has no /health, so readiness is a 200 from /v1/models."""
    NAME = "npu"
    LABEL = "flm"
    READY_PATH = "/v1/models"
    DEFAULT_IMAGE = "flm"
    MISSING = "flm not found: install FastFlowLM or set flm_bin in config"
    BUSY = "an NPU model is already running (stop it first)"

    def __init__(self, flm_bin, port, logdir):
        # image is "flm", or "python" for the tools/fake_flm stand-in
        super().__init__(flm_bin, port, logdir, npu_probe.flm_image(flm_bin))

    @property
    def flm_bin(self):            # routes.npu_mgr() refreshes this from config
        return self.binary

    @flm_bin.setter
    def flm_bin(self, value):
        self.binary = value

    def _argv(self, model_id, tag, flags):
        return build_argv(self.binary, tag, self.port, flags)

    def _looks_right(self, image, expected):
        return procs.is_flm(image, expected)
