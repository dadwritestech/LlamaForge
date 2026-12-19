"""--desktop mode: the handshake, the token-guarded /api/desktop routes, the
port fallback, and the shutdown paths. Unit tests import desktopmode directly;
the process tests start backend/server.py on free ports (never 8080/8090/8091)."""
import conftest_paths  # noqa: F401  (puts backend/ on sys.path)

import http.client
import json
import os
import queue
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
from unittest import mock

import desktopmode
import version

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = os.path.join(REPO, "backend", "server.py")
TOKEN = "t0k"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class _Null(socketserver.BaseRequestHandler):
    def handle(self):
        pass


def _tcp_server(port):
    # socketserver.TCPServer leaves SO_REUSEADDR off, so a taken port really is taken.
    return socketserver.TCPServer(("127.0.0.1", port), _Null)


class DesktopUnitTest(unittest.TestCase):
    def tearDown(self):
        desktopmode.ACTIVE = False
        desktopmode.PORTS.clear()

    def test_parse_defaults(self):
        self.assertEqual(desktopmode.parse(["s"]),
                         {"desktop": False, "port": None, "no_router": False})

    def test_parse_flags(self):
        self.assertEqual(desktopmode.parse(["s", "--desktop", "--port", "0", "--no-router"]),
                         {"desktop": True, "port": 0, "no_router": True})
        self.assertEqual(desktopmode.parse(["s", "--port=5"])["port"], 5)

    def test_enabled_false_without_active(self):
        with mock.patch.dict(os.environ, {desktopmode.TOKEN_ENV: TOKEN}):
            self.assertFalse(desktopmode.enabled())

    def test_token_ok(self):
        with mock.patch.dict(os.environ, {desktopmode.TOKEN_ENV: TOKEN}):
            self.assertTrue(desktopmode.token_ok({desktopmode.HEADER: TOKEN}))
            self.assertFalse(desktopmode.token_ok({desktopmode.HEADER: "wrong"}))
            self.assertFalse(desktopmode.token_ok({}))
        with mock.patch.dict(os.environ, {desktopmode.TOKEN_ENV: ""}):
            self.assertFalse(desktopmode.token_ok({desktopmode.HEADER: ""}))

    def test_bind_script_install_raises(self):
        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        try:
            with self.assertRaises(OSError):
                desktopmode.bind(_tcp_server, port, "k")
            self.assertNotIn("k", desktopmode.PORTS)
        finally:
            busy.close()

    def test_bind_desktop_falls_back(self):
        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        port = busy.getsockname()[1]
        desktopmode.ACTIVE = True
        srv = None
        try:
            srv = desktopmode.bind(_tcp_server, port, "k")
            bound = srv.server_address[1]
            self.assertNotEqual(bound, port)
            self.assertEqual(desktopmode.PORTS["k"], bound)
        finally:
            if srv is not None:
                srv.server_close()
            busy.close()


class DesktopPortSafetyTest(unittest.TestCase):
    """Windows: ThreadingHTTPServer sets SO_REUSEADDR, so a second one binds a
    port another process already serves. Desktop mode must notice anyway."""

    def tearDown(self):
        desktopmode.ACTIVE = False
        desktopmode.PORTS.clear()

    def _http(self, port):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        return ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)

    def test_desktop_does_not_share_a_served_port(self):
        other = self._http(0)                      # e.g. a script install's chat proxy
        port = other.server_address[1]
        desktopmode.ACTIVE = True
        try:
            mine = desktopmode.bind(self._http, port, "chat_port")
            self.assertNotEqual(mine.server_address[1], port)
            self.assertEqual(desktopmode.PORTS["chat_port"], mine.server_address[1])
            mine.server_close()
        finally:
            other.server_close()

    def test_port_zero_is_recorded(self):
        desktopmode.ACTIVE = True
        srv = desktopmode.bind(self._http, 0, "chat_port")
        try:
            self.assertEqual(desktopmode.PORTS["chat_port"], srv.server_address[1])
        finally:
            srv.server_close()

    def test_taken_sees_a_wildcard_listener(self):
        # a LAN-shared router listens on 0.0.0.0; binding 127.0.0.1 on the
        # same port still succeeds on Windows, so taken() must connect too
        s = socket.socket()
        s.bind(("0.0.0.0", 0))
        s.listen(1)
        try:
            self.assertTrue(desktopmode.taken(s.getsockname()[1]))
        finally:
            s.close()

    def test_taken(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        try:
            self.assertTrue(desktopmode.taken(s.getsockname()[1]))
        finally:
            s.close()


class SeedConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "sub", "config.json")

    def tearDown(self):
        desktopmode.ACTIVE = False
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_script_install_never_seeds(self):
        self.assertIsNone(desktopmode.seed_config(self.path))
        self.assertFalse(os.path.exists(self.path))

    def test_existing_config_untouched(self):
        desktopmode.ACTIVE = True
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "w") as f:
            f.write('{"router_port": 9999}')
        self.assertIsNone(desktopmode.seed_config(self.path))
        with open(self.path) as f:
            self.assertEqual(json.load(f), {"router_port": 9999})

    def test_first_run_avoids_a_busy_8080(self):
        desktopmode.ACTIVE = True
        with mock.patch.object(desktopmode, "taken", side_effect=lambda p: p in (8080, 8180)):
            self.assertEqual(desktopmode.seed_config(self.path), 8181)
        with open(self.path) as f:
            self.assertEqual(json.load(f), {"router_port": 8181})

    def test_first_run_keeps_a_free_8080(self):
        desktopmode.ACTIVE = True
        with mock.patch.object(desktopmode, "taken", return_value=False):
            self.assertEqual(desktopmode.seed_config(self.path), 8080)


class DesktopProcessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="lf-desktop-")
        self.ports = {"router_port": free_port(), "chat_port": free_port(),
                      "panel_port": free_port()}
        with open(os.path.join(self.tmp, "config.json"), "w", encoding="utf-8") as f:
            json.dump(self.ports, f)
        self.proc = None

    def tearDown(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=10)
        for stream in (getattr(self.proc, "stdin", None), getattr(self.proc, "stdout", None)):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if getattr(self, "stderr_file", None) is not None:
            self.stderr_file.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _spawn(self, token=True):
        env = dict(os.environ)
        env.pop(desktopmode.TOKEN_ENV, None)
        if token:
            env[desktopmode.TOKEN_ENV] = TOKEN
        self.stderr_path = os.path.join(self.tmp, "stderr.log")
        self.stderr_file = open(self.stderr_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-I", "-X", "utf8", "-X", "faulthandler", SERVER, "--desktop",
             "--data-dir", self.tmp, "--port", "0", "--no-router"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_file, env=env)
        self.lines = queue.Queue()

        def reader():
            for raw in self.proc.stdout:
                self.lines.put(raw.decode("utf-8", "replace").rstrip("\r\n"))
        threading.Thread(target=reader, daemon=True).start()

    def _diagnose(self):
        """On a hang, make the child dump every thread's stack (faulthandler
        on SIGABRT, POSIX) and return its stderr for the failure message."""
        alive = self.proc.poll() is None
        if alive and hasattr(signal, "SIGABRT"):
            try:
                os.kill(self.proc.pid, signal.SIGABRT)
                self.proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.stderr_file.flush()
        try:
            with open(self.stderr_path, encoding="utf-8", errors="replace") as f:
                err = f.read()[-6000:]
        except OSError as e:
            err = "(stderr unreadable: %s)" % e
        return "; alive=%s rc=%s; stderr:\n%s" % (alive, self.proc.returncode, err)

    def _handshake(self):
        try:
            line = self.lines.get(timeout=30)
        except queue.Empty:
            self.fail("no handshake line within 30 s" + self._diagnose())
        return json.loads(line)

    def _request(self, port, method, path, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, data
        finally:
            conn.close()

    def _panel_port(self, hs):
        return urllib.parse.urlsplit(hs["url"]).port

    def test_handshake(self):
        self._spawn()
        hs = self._handshake()
        self.assertTrue(hs["ready"])
        port = self._panel_port(hs)
        self.assertNotIn(port, (0, self.ports["panel_port"]))
        self.assertEqual(hs["version"], version.VERSION)
        self.assertIn(str(self.ports["chat_port"]), hs["chat_url"])

    def test_status_needs_token(self):
        self._spawn()
        port = self._panel_port(self._handshake())
        status, _ = self._request(port, "GET", "/api/desktop/status",
                                  headers={"Host": f"127.0.0.1:{port}"})
        self.assertEqual(status, 403)
        status, data = self._request(port, "GET", "/api/desktop/status",
                                     headers={"Host": f"127.0.0.1:{port}",
                                              desktopmode.HEADER: TOKEN})
        self.assertEqual(status, 200)
        body = json.loads(data)
        for key in ("loaded", "total", "router_up"):
            self.assertIn(key, body)
        self.assertFalse(body["router_up"])

    def test_no_token_env_404(self):
        self._spawn(token=False)
        port = self._panel_port(self._handshake())
        status, _ = self._request(port, "GET", "/api/desktop/status",
                                  headers={"Host": f"127.0.0.1:{port}",
                                           desktopmode.HEADER: TOKEN})
        self.assertEqual(status, 404)

    def test_shutdown(self):
        self._spawn()
        port = self._panel_port(self._handshake())
        status, _ = self._request(port, "POST", "/api/desktop/shutdown",
                                  headers={"Host": f"127.0.0.1:{port}",
                                           desktopmode.HEADER: TOKEN,
                                           "Content-Type": "application/json"},
                                  body=b"{}")
        self.assertEqual(status, 200)
        self.assertEqual(self.proc.wait(timeout=15), 0)

    def test_stdin_eof_exits(self):
        self._spawn()
        self._handshake()
        self.proc.stdin.close()
        self.assertEqual(self.proc.wait(timeout=15), 0)

    def test_chat_port_fallback(self):
        busy = socket.socket()
        busy.bind(("127.0.0.1", self.ports["chat_port"]))
        busy.listen(1)
        try:
            self._spawn()
            hs = self._handshake()
            self.assertTrue(hs["ready"])
            self.assertNotIn(f":{self.ports['chat_port']}/", hs["chat_url"])
        finally:
            busy.close()


if __name__ == "__main__":
    unittest.main()
