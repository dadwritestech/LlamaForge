import conftest_paths  # noqa: F401
import contextlib, http.client, io, json, os, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler
from osplat import ThreadingHTTPServer  # no reverse-DNS on bind (macOS CI)
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "tools", "fake_flm"))
import fake_flm  # noqa: E402


class HelperTests(unittest.TestCase):
    def test_add_usage_sets_model_and_speeds(self):
        body = {"model": "x.gguf", "usage": {"prompt_tokens": 5, "completion_tokens": 7},
                "timings": {"predicted_per_second": 12.5, "prompt_per_second": 80.0}}
        out = fake_flm.add_usage(body, "m:1b")
        self.assertEqual(out["model"], "m:1b")
        self.assertEqual(out["usage"]["decoding_speed_tps"], 12.5)
        self.assertEqual(out["usage"]["prefill_speed_tps"], 80.0)
        self.assertEqual(out["usage"]["completion_tokens"], 7)

    def test_add_usage_without_timings_leaves_usage_alone(self):
        out = fake_flm.add_usage({"model": "x", "choices": []}, "m:1b")
        self.assertEqual(out["model"], "m:1b")
        self.assertNotIn("usage", out)

    def test_prepare_request_asks_for_usage_only_when_streaming(self):
        s = json.loads(fake_flm.prepare_request({"messages": [], "stream": True}))
        self.assertEqual(s["stream_options"], {"include_usage": True})
        n = json.loads(fake_flm.prepare_request({"messages": []}))
        self.assertNotIn("stream_options", n)

    def test_rewrite_sse_line(self):
        line = b'data: {"model":"x","choices":[],"timings":{"predicted_per_second":9.0}}\n'
        out = fake_flm.rewrite_sse_line(line, "m:1b")
        obj = json.loads(out[len(b"data: "):])
        self.assertEqual(obj["model"], "m:1b")
        self.assertEqual(obj["usage"]["decoding_speed_tps"], 9.0)
        self.assertTrue(out.endswith(b"\n"))
        for passthru in (b"data: [DONE]\n", b"\n", b": keepalive\n", b"data: {nope\n"):
            self.assertEqual(fake_flm.rewrite_sse_line(passthru, "m:1b"), passthru)

    def test_host_ok(self):
        self.assertTrue(fake_flm.host_ok("127.0.0.1:8082", None, 8082))
        self.assertTrue(fake_flm.host_ok("localhost:8082", None, 8082))
        self.assertTrue(fake_flm.host_ok(None, None, 8082))
        self.assertFalse(fake_flm.host_ok("evil.example:8082", None, 8082))
        self.assertFalse(fake_flm.host_ok("127.0.0.1:8082", "http://evil.example", 8082))
        self.assertTrue(fake_flm.host_ok("127.0.0.1:8082", "http://127.0.0.1:8090", 8082))

    def test_llama_argv_is_cpu_and_loopback(self):
        argv = fake_flm.llama_argv("C:/b/llama-server.exe", "C:/m/x.gguf", 9100, 4096)
        self.assertEqual(argv[0], "C:/b/llama-server.exe")
        self.assertEqual(argv[argv.index("-ngl") + 1], "0")
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(argv[argv.index("--port") + 1], "9100")
        self.assertEqual(argv[argv.index("-c") + 1], "4096")
        self.assertEqual(argv[argv.index("-m") + 1], "C:/m/x.gguf")

    def test_load_models_from_env_and_garbage(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "models.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"m:1b": "C:/m/x.gguf"}, f)
            with mock.patch.dict(os.environ, {"FAKE_FLM_MODELS": p}):
                self.assertEqual(fake_flm.load_models(), {"m:1b": "C:/m/x.gguf"})
            with open(p, "w", encoding="utf-8") as f:
                f.write("{nope")
            with mock.patch.dict(os.environ, {"FAKE_FLM_MODELS": p}):
                self.assertEqual(fake_flm.load_models(), {})

    def test_version_says_fake(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(fake_flm.main(["version"]), 0)
        self.assertIn("fake", buf.getvalue().lower())

    def test_serve_unknown_tag_fails_without_spawning(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "models.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump({}, f)
            with mock.patch.dict(os.environ, {"FAKE_FLM_MODELS": p}), \
                 mock.patch.object(fake_flm.subprocess, "Popen") as popen, \
                 contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(fake_flm.main(["serve", "nope:1b", "--port", "1"]), 2)
            popen.assert_not_called()


CANNED = {"id": "c1", "object": "chat.completion", "model": "x.gguf",
          "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}}],
          "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
          "timings": {"predicted_per_second": 20.0, "prompt_per_second": 100.0}}


class Upstream(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Upstream.seen.append(body)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"model": "x.gguf", "choices": [{"delta": {"content": "hi"}}]}
            last = {"model": "x.gguf", "choices": [], "usage": CANNED["usage"],
                    "timings": CANNED["timings"]}
            for obj in (chunk, last):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            return
        data = json.dumps(CANNED).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.up = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=self.up.serve_forever, daemon=True).start()
        self.ready = True
        self.srv = fake_flm.make_server("127.0.0.1", 0, "m:1b",
                                        f"http://127.0.0.1:{self.up.server_address[1]}",
                                        lambda: self.ready)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.port = self.srv.server_address[1]

    def tearDown(self):
        for s in (self.srv, self.up):
            s.shutdown()
            s.server_close()

    def _req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        data = json.dumps(body).encode() if body is not None else None
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        out = (r.status, r.read())
        c.close()
        return out

    def test_bind_skips_reverse_dns(self):
        with mock.patch("socket.getfqdn", side_effect=AssertionError("reverse DNS")):
            srv = fake_flm.make_server("127.0.0.1", 0, "m:1b", "http://127.0.0.1:1",
                                       lambda: True)
        srv.server_close()

    def test_models_503_until_ready_then_200_with_tag(self):
        self.ready = False
        self.assertEqual(self._req("GET", "/v1/models")[0], 503)
        self.ready = True
        st, raw = self._req("GET", "/v1/models")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["data"][0]["id"], "m:1b")

    def test_chat_non_stream_adds_speed_and_tag(self):
        st, raw = self._req("POST", "/v1/chat/completions",
                            {"model": "m:1b", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(st, 200)
        obj = json.loads(raw)
        self.assertEqual(obj["model"], "m:1b")
        self.assertEqual(obj["usage"]["decoding_speed_tps"], 20.0)

    def test_chat_stream_requests_usage_and_rewrites_chunks(self):
        st, raw = self._req("POST", "/v1/chat/completions",
                            {"model": "m:1b", "stream": True, "messages": []})
        self.assertEqual(st, 200)
        self.assertEqual(Upstream.seen[-1]["stream_options"], {"include_usage": True})
        datas = [l[6:] for l in raw.split(b"\n") if l.startswith(b"data: ")]
        self.assertEqual(datas[-1], b"[DONE]")
        last = json.loads(datas[-2])
        self.assertEqual(last["model"], "m:1b")
        self.assertEqual(last["usage"]["decoding_speed_tps"], 20.0)

    def test_foreign_host_refused(self):
        st, _ = self._req("GET", "/v1/models", headers={"Host": "evil.example"})
        self.assertEqual(st, 403)

    def test_chat_503_while_loading(self):
        self.ready = False
        st, _ = self._req("POST", "/v1/chat/completions", {"messages": []})
        self.assertEqual(st, 503)

    def test_unknown_path_404(self):
        self.assertEqual(self._req("GET", "/nope")[0], 404)


if __name__ == "__main__":
    unittest.main()
