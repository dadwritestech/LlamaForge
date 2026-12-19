"""FastFlowLM process manager: one `flm serve <tag>` at a time, native (no WSL).

FLM serves one LLM per server and has no /health, so readiness is a 200 from
/v1/models. The child is recorded in logs/npu.json (pid + port + model) so a
panel restart can adopt it and stop.ps1/procs.plan() can stop it by PID with an
image check — never by process name. Pure stdlib."""
import os, re, threading, time, urllib.request

import atomicio, npu_probe, procs, slotproc

READY_TIMEOUT = 300
HEALTH_INTERVAL = 2
READY_PATH = "/v1/models"
LIVENESS_SECS = 5      # how often an adopted flm (no Popen to poll) is looked up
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


class Manager:
    def __init__(self, flm_bin, port, logdir):
        self.flm_bin, self.port, self.logdir = flm_bin, port, logdir
        self.image = npu_probe.flm_image(flm_bin)   # "flm", or "python" for the stand-in
        self.instance = None          # {model_id, port, state, started_at, pid}
        self.lock = threading.Lock()

    def _record_path(self):
        return os.path.join(self.logdir, "npu.json")

    # ---------- lifecycle ----------
    def start(self, model_id, tag, flags):
        if not self.flm_bin or not os.path.isfile(self.flm_bin):
            return False, "flm not found: install FastFlowLM or set flm_bin in config"
        self._reap()
        with self.lock:
            old = self.instance
        if old and old["state"] == "failed":
            self.stop(old["model_id"])     # timed out but maybe still alive: free the port
        with self.lock:
            if self.instance:
                return False, "an NPU model is already running (stop it first)"
            try:
                proc = slotproc._popen(build_argv(self.flm_bin, tag, self.port, flags),
                                       os.path.join(self.logdir, "npu.log"))
            except OSError as e:
                return False, f"could not start flm: {e}"
            self.instance = {"model_id": model_id, "port": self.port, "state": "starting",
                             "started_at": time.time(), "pid": proc.pid, "proc": proc}
            os.makedirs(self.logdir, exist_ok=True)
            atomicio.write_json(self._record_path(), {
                "pid": proc.pid, "port": self.port, "model_id": model_id,
                "image": self.image, "started_at": self.instance["started_at"]})
        threading.Thread(target=self._await_ready, args=(model_id,), daemon=True).start()
        return True, ""

    def _await_ready(self, model_id):
        deadline = time.time() + READY_TIMEOUT
        while time.time() < deadline:
            time.sleep(HEALTH_INTERVAL)
            if not self._alive(model_id):
                self._set_state(model_id, "failed")
                return
            if self._health_ok():
                self._set_state(model_id, "ready")
                return
            self._set_state(model_id, "loading")
        self._set_state(model_id, "failed")

    def _alive(self, model_id):
        with self.lock:
            inst = self.instance
        if not inst or inst["model_id"] != model_id:
            return False
        ent = procs.table().get(inst["pid"])
        return bool(ent and procs.is_flm(ent[1], self.image))

    def _health_ok(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{READY_PATH}",
                                        timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def stop(self, model_id):
        with self.lock:
            inst = self.instance
        if inst and inst["model_id"] == model_id:
            ent = procs.table().get(inst["pid"])
            if ent and procs.is_flm(ent[1], self.image):   # image check: never a recycled PID
                procs.kill(inst["pid"])
                deadline = time.time() + 15
                while time.time() < deadline and self._health_ok():
                    time.sleep(0.5)
            with self.lock:
                self.instance = None
            try:
                os.remove(self._record_path())
            except OSError:
                pass
        return True

    # ---------- liveness ----------
    def _dead(self, inst):
        """True once the flm behind `inst` has exited. A process we started is
        polled (cheap); an adopted one is looked up in the process table at
        most every LIVENESS_SECS, so /api/state polling stays cheap."""
        proc = inst.get("proc")
        if proc is not None:
            return proc.poll() is not None
        now = time.time()
        if now - inst.setdefault("checked", now) < LIVENESS_SECS:
            return False
        inst["checked"] = now
        ent = procs.table().get(inst["pid"])
        return not (ent and procs.is_flm(ent[1], self.image))

    def _reap(self):
        """A crashed or externally killed flm (stop.ps1, Task Manager) becomes
        "failed" and its record goes, so the next load is not refused."""
        with self.lock:
            inst = self.instance
        if not inst or inst["state"] == "failed" or not self._dead(inst):
            return
        with self.lock:
            if self.instance is inst:
                inst["state"] = "failed"
        try:
            os.remove(self._record_path())
        except OSError:
            pass

    # ---------- state ----------
    def _set_state(self, model_id, state):
        with self.lock:
            if self.instance and self.instance["model_id"] == model_id:
                self.instance["state"] = state

    def is_ready(self, model_id):
        self._reap()
        with self.lock:
            return bool(self.instance and self.instance["model_id"] == model_id
                        and self.instance["state"] == "ready")

    def status(self):
        self._reap()
        with self.lock:
            i = self.instance
            if not i:
                return []
            return [{"model_id": i["model_id"], "port": i["port"], "state": i["state"],
                     "started_at": i["started_at"],
                     "endpoint": f"http://127.0.0.1:{i['port']}"}]

    def reconcile(self):
        """Startup: adopt a live flm from logs/npu.json, else drop the stale record."""
        try:
            import json
            with open(self._record_path(), encoding="utf-8") as f:
                rec = json.load(f)
            pid = int(rec["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        ent = procs.table().get(pid)
        if not (ent and procs.is_flm(ent[1], rec.get("image", "flm"))):
            try:
                os.remove(self._record_path())
            except OSError:
                pass
            return
        with self.lock:
            self.instance = {"model_id": rec["model_id"], "port": rec.get("port", self.port),
                             "state": "loading", "started_at": rec.get("started_at", 0),
                             "pid": pid}
        if self._health_ok():
            self._set_state(rec["model_id"], "ready")
