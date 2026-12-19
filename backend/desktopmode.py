"""--desktop: the contract with the optional desktop shell (desktop/).

Nothing here does anything unless server.py was started with --desktop. A
script install never sees it. The shell reads ONE JSON line on stdout (the
handshake), owns our stdin (EOF = the shell died, so we exit), and talks to
/api/desktop/* with the token it put in LLAMAFORGE_DESKTOP_TOKEN.
"""
import hmac
import json
import os
import socket
import sys
import threading

TOKEN_ENV = "LLAMAFORGE_DESKTOP_TOKEN"
HEADER = "X-LlamaForge-Desktop"
ACTIVE = False
PORTS = {}      # key -> port actually bound, when it differs from config
_OUT = None     # the real stdout, kept for the handshake line


def parse(argv):
    """{"desktop", "port", "no_router"} from argv. port None = use config."""
    o = {"desktop": False, "port": None, "no_router": False}
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--desktop":
            o["desktop"] = True
        elif a == "--no-router":
            o["no_router"] = True
        elif a == "--port" and i + 1 < len(argv):
            o["port"] = int(argv[i + 1])
            i += 1
        elif a.startswith("--port="):
            o["port"] = int(a.split("=", 1)[1])
        i += 1
    return o


def enter():
    """Desktop mode on: stdout carries only the handshake; every other print
    goes to stderr (the shell logs it)."""
    global ACTIVE, _OUT
    ACTIVE = True
    _OUT = sys.stdout
    sys.stdout = sys.stderr


def handshake(**fields):
    out = _OUT or sys.stdout
    out.write(json.dumps(fields) + "\n")
    out.flush()


def port(c, key, default):
    """The port a listener really has: the bound one in desktop mode, else config's."""
    return PORTS.get(key) or c.get(key, default)


def taken(port):
    """True when something already listens on port. Two probes, because
    Windows fools either alone: ThreadingHTTPServer sets SO_REUSEADDR (so a
    second one shares a served port), and binding 127.0.0.1 succeeds while
    another process holds 0.0.0.0 (a LAN-shared router). So: does anything
    answer a connect, and does a plain bind fail?"""
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    c.settimeout(0.5)
    try:
        if c.connect_ex(("127.0.0.1", port)) == 0:
            return True
    except OSError:
        pass
    finally:
        c.close()
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        return False
    except OSError:
        return True
    finally:
        s.close()


def bind(make, want, key):
    """make(port) -> server. In desktop mode a taken port falls back to a free
    one (recorded in PORTS); a script install keeps its old behaviour."""
    if ACTIVE and want and taken(want):
        srv = make(0)
    else:
        try:
            srv = make(want)
        except OSError:
            if not ACTIVE:
                raise
            srv = make(0)
    if srv.server_address[1] != want:
        PORTS[key] = srv.server_address[1]
    return srv


def seed_config(path):
    """First desktop run only: a script install may already own the router's
    usual 8080, and adopting its router (different key, different models)
    would be wrong. Pick 8080 when free, else the first free of 8180-8199."""
    if not ACTIVE or os.path.exists(path):
        return None
    router = 8080
    if taken(router):
        router = next((p for p in range(8180, 8200) if not taken(p)), 8180)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"router_port": router}, f, indent=2)
    return router


def enabled():
    return ACTIVE and bool(os.environ.get(TOKEN_ENV, ""))


def token_ok(headers):
    want = os.environ.get(TOKEN_ENV, "")
    got = headers.get(HEADER, "") or ""
    return bool(want) and hmac.compare_digest(want.encode(), got.encode())


def watch_stdin(on_eof):
    """The shell holds our stdin open; EOF means it went away."""
    def run():
        try:
            while sys.stdin.buffer.read(4096):
                pass
        except (OSError, ValueError):
            pass
        on_eof()
    threading.Thread(target=run, daemon=True, name="desktop-stdin").start()
