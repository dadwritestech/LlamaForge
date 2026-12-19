"""Smoke-test a staged desktop build: start the bundled Python on the bundled
backend in --desktop mode, read the handshake, ask for a clean shutdown.

    python desktop/scripts/smoke.py

Exits 0 when the backend says ready and stops on request. CI runs this before
packaging, so a broken stage never becomes an installer. Stdlib only.
"""
import http.client, json, os, queue, subprocess, sys, tempfile, threading

HERE = os.path.dirname(os.path.abspath(__file__))
STAGED = os.path.join(os.path.dirname(HERE), "staged")


def staged_python():
    win = os.path.join(STAGED, "python", "python.exe")
    return win if os.path.exists(win) else os.path.join(STAGED, "python", "bin", "python3")


def main():
    data = tempfile.mkdtemp(prefix="lf-smoke-")
    # keep the smoke run off any real ports: let the panel and chat proxy fall back
    with open(os.path.join(data, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"router_port": 1, "chat_port": 0}, f)
    token = os.urandom(16).hex()
    env = dict(os.environ, LLAMAFORGE_DESKTOP_TOKEN=token)
    server = os.path.join(STAGED, "app", "backend", "server.py")
    proc = subprocess.Popen(
        [staged_python(), "-I", "-X", "utf8", server, "--desktop", "--data-dir", data,
         "--port", "0", "--no-router"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, env=env)
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(l) for l in proc.stdout], daemon=True).start()
    try:
        hs = json.loads(lines.get(timeout=60))
        print("handshake:", hs)
        if not hs.get("ready"):
            return 1
        port = int(hs["url"].rstrip("/").rsplit(":", 1)[1])
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/api/desktop/status", headers={"X-LlamaForge-Desktop": token})
        r = c.getresponse()
        print("status:", r.status, r.read().decode())
        if r.status != 200:
            return 1
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("POST", "/api/desktop/shutdown", body="{}",
                  headers={"X-LlamaForge-Desktop": token, "Content-Type": "application/json"})
        print("shutdown:", c.getresponse().status)
        proc.wait(timeout=20)
        print("exited:", proc.returncode)
        return 0 if proc.returncode == 0 else 1
    except Exception as e:
        print("smoke test failed:", type(e).__name__, e)
        return 1
    finally:
        if proc.poll() is None:
            proc.kill()


if __name__ == "__main__":
    sys.exit(main())
