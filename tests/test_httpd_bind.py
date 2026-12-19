import conftest_paths  # noqa: F401  (puts backend/ on sys.path)

import socket
import unittest
from http.server import BaseHTTPRequestHandler
from unittest import mock

import chatproxy
import osplat
import phone
import server


class NoReverseDnsOnBind(unittest.TestCase):
    """http.server's server_bind() calls socket.getfqdn(), a reverse-DNS
    lookup that can stall startup for 30 s+ (macOS CI hung on it)."""

    def test_bind_skips_getfqdn(self):
        with mock.patch.object(socket, "getfqdn", side_effect=AssertionError("reverse DNS")):
            srv = osplat.ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        try:
            self.assertEqual(srv.server_name, "127.0.0.1")
            self.assertTrue(srv.daemon_threads)
        finally:
            srv.server_close()

    def test_every_server_uses_it(self):
        for mod in (server, chatproxy, phone):
            self.assertIs(mod.ThreadingHTTPServer, osplat.ThreadingHTTPServer, mod.__name__)


if __name__ == "__main__":
    unittest.main()
