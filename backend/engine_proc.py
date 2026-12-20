"""One engine process at a time, owned by the panel.

Start it, wait until its health URL answers, stop it by the recorded PID with an
image check (never by process name, never a recycled PID), notice when it dies,
and adopt a live one after a panel restart. The child is recorded in
logs/<NAME>.json so stop.ps1 / procs.plan() can find it too.

Extracted from npu_ctl.Manager so the NPU (FastFlowLM) and CPU (llama-server)
engines share one lifecycle. A subclass sets NAME, LABEL, READY_PATH,
DEFAULT_IMAGE, MISSING, BUSY and implements _argv() and _looks_right().
Pure stdlib."""
import json, os, threading, time, urllib.request

import atomicio, procs, slotproc

READY_TIMEOUT = 300
HEALTH_INTERVAL = 2
LIVENESS_SECS = 5      # how often an adopted child (no Popen to poll) is looked up


class ProcManager:
    NAME = "engine"                 # logs/<NAME>.json and logs/<NAME>.log
    LABEL = "engine"                # used in "could not start <LABEL>: ..."
    READY_PATH = "/health"
    DEFAULT_IMAGE = ""              # image assumed for a record written without one
    MISSING = "engine binary not found"
    BUSY = "a model is already running on this engine (stop it first)"

    def __init__(self, binary, port, logdir, image):
        self.binary, self.port, self.logdir, self.image = binary, port, logdir, image
        self.instance = None          # {model_id, port, state, started_at, pid[, proc]}
        self.lock = threading.Lock()

    # ---------- subclass hooks ----------
    def _argv(self, model_id, ref, flags):
        raise NotImplementedError

    def _looks_right(self, image, expected):
        raise NotImplementedError

    def _record_path(self):
        return os.path.join(self.logdir, f"{self.NAME}.json")

    def _drop_record(self):
        try:
            os.remove(self._record_path())
        except OSError:
            pass

    # ---------- lifecycle ----------
    def start(self, model_id, ref, flags):
        if not self.binary or not os.path.isfile(self.binary):
            return False, self.MISSING
        self._reap()
        with self.lock:
            old = self.instance
        if old and old["state"] == "failed":
            self.stop(old["model_id"])     # timed out but maybe still alive: free the port
        with self.lock:
            if self.instance:
                return False, self.BUSY
            try:
                proc = slotproc._popen(self._argv(model_id, ref, flags),
                                       os.path.join(self.logdir, f"{self.NAME}.log"))
            except OSError as e:
                return False, f"could not start {self.LABEL}: {e}"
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
        return bool(ent and self._looks_right(ent[1], self.image))

    def _health_ok(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{self.READY_PATH}",
                                        timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def stop(self, model_id):
        with self.lock:
            inst = self.instance
        if inst and inst["model_id"] == model_id:
            ent = procs.table().get(inst["pid"])
            if ent and self._looks_right(ent[1], self.image):   # never a recycled PID
                procs.kill(inst["pid"])
                deadline = time.time() + 15
                while time.time() < deadline and self._health_ok():
                    time.sleep(0.5)
            with self.lock:
                self.instance = None
            self._drop_record()
        return True

    # ---------- liveness ----------
    def _dead(self, inst):
        """True once the child behind `inst` has exited. A process we started is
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
        return not (ent and self._looks_right(ent[1], self.image))

    def _reap(self):
        """A crashed or externally killed child (stop.ps1, Task Manager) becomes
        "failed" and its record goes, so the next load is not refused."""
        with self.lock:
            inst = self.instance
        if not inst or inst["state"] == "failed" or not self._dead(inst):
            return
        with self.lock:
            if self.instance is inst:
                inst["state"] = "failed"
        self._drop_record()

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
        """Startup: adopt a live child from logs/<NAME>.json, else drop the stale record."""
        try:
            with open(self._record_path(), encoding="utf-8") as f:
                rec = json.load(f)
            pid = int(rec["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        ent = procs.table().get(pid)
        if not (ent and self._looks_right(ent[1], rec.get("image", self.DEFAULT_IMAGE))):
            self._drop_record()
            return
        with self.lock:
            self.instance = {"model_id": rec["model_id"], "port": rec.get("port", self.port),
                             "state": "loading", "started_at": rec.get("started_at", 0),
                             "pid": pid}
        if self._health_ok():
            self._set_state(rec["model_id"], "ready")
