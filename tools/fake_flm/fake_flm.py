"""Dev-only FastFlowLM stand-in for machines without an AMD Ryzen AI NPU.

Speaks the slice of FLM that LlamaForge uses -- `flm version`, `flm list`,
`flm serve <tag> --host --port --ctx-len ...` and the OpenAI-style HTTP API
(`GET /v1/models` = 200 once ready, `POST /v1/chat/completions` with
`usage.decoding_speed_tps`) -- but runs the model on the CPU through
llama.cpp (`llama-server -ngl 0`). Point `flm_bin` in config.json at this
file to exercise the NPU engine end to end. NOT an NPU and never shipped.

Tags map to GGUF files in models.json next to this file (gitignored; copy
models.example.json) or the file named by $FAKE_FLM_MODELS. The llama-server
binary is $FAKE_FLM_LLAMA, else `server_bin` from the repo's config.json.
Pure stdlib."""
import argparse, ctypes, json, os, signal, socket, subprocess, sys, threading, time
import socketserver, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

VERSION = "FLM v1.0.13-fake-cpu"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOOPBACK = ("127.0.0.1", "localhost", "::1", "[::1]")
# Upstream is always 127.0.0.1: never route it through $HTTP_PROXY.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ---------- pure helpers ----------
def models_path():
    return os.environ.get("FAKE_FLM_MODELS") or os.path.join(HERE, "models.json")


def load_models():
    """{tag: gguf_path}; {} when the file is missing or garbage."""
    try:
        with open(models_path(), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items()}


def llama_bin():
    env = os.environ.get("FAKE_FLM_LLAMA")
    if env:
        return env
    try:
        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
            return str(json.load(f).get("server_bin") or "")   # read only server_bin
    except (OSError, ValueError, AttributeError):
        return ""


def llama_argv(server_bin, gguf, port, ctx):
    return [server_bin, "-m", gguf, "--host", "127.0.0.1", "--port", str(int(port)),
            "-ngl", "0", "-c", str(int(ctx))]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _hostname(value):
    value = (value or "").strip()
    if value.startswith("["):
        return value.split("]")[0] + "]"
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


def host_ok(host, origin, port):
    """Mimic FLM: refuse a foreign Host header or a foreign browser Origin."""
    if host and _hostname(host).lower() not in LOOPBACK:
        return False
    if origin and (urlsplit(origin).hostname or "").lower() not in LOOPBACK:
        return False
    return True


def add_usage(obj, tag):
    """Report the tag as the model and copy llama.cpp timings into FLM-style
    usage speed fields."""
    obj["model"] = tag
    t = obj.get("timings")
    if isinstance(t, dict):
        usage = obj.get("usage")
        if not isinstance(usage, dict):
            usage = obj["usage"] = {}
        if "predicted_per_second" in t:
            usage["decoding_speed_tps"] = t["predicted_per_second"]
        if "prompt_per_second" in t:
            usage["prefill_speed_tps"] = t["prompt_per_second"]
    return obj


def prepare_request(body):
    body = dict(body)
    if body.get("stream"):
        body["stream_options"] = {"include_usage": True}
    return json.dumps(body).encode("utf-8")


def rewrite_sse_line(line, tag):
    if not line.startswith(b"data: "):
        return line
    payload = line[len(b"data: "):].strip()
    if payload == b"[DONE]":
        return line
    try:
        obj = json.loads(payload)
    except ValueError:
        return line
    if not isinstance(obj, dict):
        return line
    return b"data: " + json.dumps(add_usage(obj, tag)).encode("utf-8") + b"\n"


# ---------- HTTP front ----------
def make_server(host, port, tag, upstream, ready_fn, quiet=True):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            if not quiet:
                super().log_message(*a)

        def _json(self, status, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _guard(self):
            if not host_ok(self.headers.get("Host"), self.headers.get("Origin"),
                           self.server.server_address[1]):
                self._json(403, {"error": {"message": "forbidden host or origin"}})
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            if self.path.split("?")[0] != "/v1/models":
                return self._json(404, {"error": {"message": "not found"}})
            if not ready_fn():
                return self._json(503, {"error": {"message": "model loading"}})
            self._json(200, {"object": "list", "data": [
                {"id": tag, "object": "model", "owned_by": "fake-flm-cpu"}]})

        def do_POST(self):
            # Drain the body before ANY reply: closing with unread bytes can RST
            # the socket, so the client sees a reset instead of our 403/404/503.
            try:
                raw = self.rfile.read(max(0, int(self.headers.get("Content-Length") or 0)))
            except ValueError:
                raw = None
            if not self._guard():
                return
            if self.path.split("?")[0] != "/v1/chat/completions":
                return self._json(404, {"error": {"message": "not found"}})
            if not ready_fn():
                return self._json(503, {"error": {"message": "model loading"}})
            try:
                if raw is None:
                    raise ValueError
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._json(400, {"error": {"message": "invalid JSON body"}})
            req = urllib.request.Request(upstream + "/v1/chat/completions",
                                         data=prepare_request(body),
                                         headers={"Content-Type": "application/json"})
            try:
                resp = _OPENER.open(req, timeout=600)
            except urllib.error.HTTPError as e:
                with e:
                    data = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            except OSError as e:
                return self._json(502, {"error": {"message": f"upstream: {e}"}})
            with resp:
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for line in resp:
                        self.wfile.write(rewrite_sse_line(line, tag))
                        self.wfile.flush()
                    self.close_connection = True
                    return
                try:
                    obj = json.loads(resp.read())
                except ValueError:
                    return self._json(502, {"error": {"message": "upstream sent bad JSON"}})
                self._json(200, add_usage(obj, tag))

    return _Server((host, port), Handler)


class _Server(ThreadingHTTPServer):
    """Stock server_bind() does socket.getfqdn(host), a reverse-DNS lookup that
    stalls 30 s+ on macOS runners. Record the bound host instead (same fix as
    backend/osplat.ThreadingHTTPServer; this tool doesn't import backend/)."""

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


# ---------- child lifetime ----------
_JOB = None      # kept referenced so the job handle lives as long as we do


def kill_with_parent(proc):
    """Windows: put the child in a Job Object with KILL_ON_JOB_CLOSE, so the OS
    kills llama-server when this process dies (procs.kill = taskkill /F, no /T)."""
    global _JOB
    if os.name != "nt":
        return
    from ctypes import wintypes

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                            ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x2000     # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    k32.AssignProcessToJobObject(job, int(proc._handle))
    _JOB = job


def _upstream_ready(proc, upstream):
    if proc.poll() is not None:
        return False
    try:
        with _OPENER.open(upstream + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


# ---------- CLI ----------
def main(argv=None):
    p = argparse.ArgumentParser(prog="flm", description="FastFlowLM CPU stand-in (dev only)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("version")
    sub.add_parser("list")
    s = sub.add_parser("serve")
    s.add_argument("tag")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=52625)
    s.add_argument("--ctx-len", type=int, default=4096)
    for opt in ("--pmode", "--q-len", "--prefill-chunk-len", "--prefix-cache-mb", "--socket"):
        s.add_argument(opt)              # accepted like FLM; meaningless on the CPU
    s.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)

    if a.cmd == "version":
        print(VERSION)
        return 0
    if a.cmd == "list":
        for tag, path in sorted(load_models().items()):
            print(f"{tag}\t{path}")
        return 0

    gguf = load_models().get(a.tag)
    if not gguf or not os.path.isfile(gguf):
        print(f"fake flm: unknown tag {a.tag!r} (add it to {models_path()})", file=sys.stderr)
        return 2
    server_bin = llama_bin()
    if not server_bin or not os.path.isfile(server_bin):
        print("fake flm: llama-server not found (set FAKE_FLM_LLAMA or server_bin)",
              file=sys.stderr)
        return 2
    up_port = free_port()
    child = subprocess.Popen(llama_argv(server_bin, gguf, up_port, a.ctx_len))
    kill_with_parent(child)
    upstream = f"http://127.0.0.1:{up_port}"
    state = {"ready": False}

    def ready():
        if not state["ready"]:
            state["ready"] = _upstream_ready(child, upstream)
        return state["ready"]

    def watch():                     # llama-server died -> so do we (manager sees "failed")
        child.wait()
        os._exit(3)

    # POSIX stops us with SIGTERM; make it unwind so `finally` stops llama-server.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    threading.Thread(target=watch, daemon=True).start()
    try:
        srv = make_server(a.host, a.port, a.tag, upstream, ready, quiet=a.quiet)
    except BaseException:            # port taken etc.: don't orphan llama-server
        child.terminate()
        raise
    print(f"fake flm: {a.tag} on CPU via llama.cpp, http://{a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        child.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
