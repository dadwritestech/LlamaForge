import conftest_paths  # noqa: F401
import io, json, unittest
from unittest import mock

import npu_proxy, routes


class FakeMgr:
    def __init__(self, ready=True):
        self.ready = ready

    def is_ready(self, mid):
        return self.ready


class FakeHTTP:
    def __init__(self, payload, status=200):
        self.status, self._buf = status, io.BytesIO(json.dumps(payload).encode())

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeStream:
    status = 200

    def __init__(self, lines):
        self._lines = lines

    def __iter__(self):
        return iter(self._lines)

    def close(self):
        pass


TIMINGS = {"cache_n": 1, "prompt_n": 9, "predicted_n": 20, "predicted_ms": 800.0}


class UsageTests(unittest.TestCase):
    def test_flm_usage_unchanged(self):
        self.assertEqual(npu_proxy.usage_of({"usage": {"prompt_tokens": 2, "completion_tokens": 4,
                                                       "decoding_speed_tps": 8.0}}), (2, 4, 0.5))

    def test_llama_nonstream_uses_timings_for_speed(self):
        u = npu_proxy.usage_of({"usage": {"prompt_tokens": 10, "completion_tokens": 20},
                                "timings": TIMINGS})
        self.assertEqual(u, (10, 20, 0.8))

    def test_llama_stream_chunk_has_only_timings(self):
        self.assertEqual(npu_proxy.usage_of({"choices": [], "timings": TIMINGS}), (10, 20, 0.8))

    def test_nothing_usable(self):
        self.assertIsNone(npu_proxy.usage_of({"choices": []}))
        self.assertIsNone(npu_proxy.usage_of({"timings": {"prompt_n": "x", "predicted_n": 1}}))


class CpuRouteTests(unittest.TestCase):
    def setUp(self):
        self._cfg = mock.patch.object(routes, "cfg", return_value={
            "cpu_port": 8083, "npu_port": 8082, "router_port": 8080,
            "router_api_key": "SECRET", "router_host": "127.0.0.1"})
        self._cfg.start()
        self._mgr = mock.patch.object(routes, "cpu_mgr", return_value=FakeMgr())
        self._mgr.start()

    def tearDown(self):
        self._mgr.stop()
        self._cfg.stop()

    def test_nonstream_goes_to_cpu_server_without_router_key(self):
        seen = {}

        def fake_urlopen(req, timeout=0):
            seen["url"], seen["body"] = req.full_url, json.loads(req.data.decode())
            seen["headers"] = {k.lower(): v for k, v in req.header_items()}
            return FakeHTTP({"model": "D:/m/small.gguf", "choices": [],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                             "timings": TIMINGS})
        with mock.patch.object(routes.urllib.request, "urlopen", fake_urlopen), \
             mock.patch.object(routes.stats.TRACKER, "record_usage") as rec:
            status, data = routes._router_openai({"model": "cpu:small", "messages": []})
        self.assertEqual(status, 200)
        self.assertEqual(seen["url"], "http://127.0.0.1:8083/v1/chat/completions")
        self.assertEqual(seen["body"]["model"], "cpu:small")
        self.assertNotIn("authorization", seen["headers"])
        self.assertEqual(data["model"], "cpu:small")
        rec.assert_called_once_with("cpu:small", 10, 20, 0.8)

    def test_not_loaded_is_503(self):
        with mock.patch.object(routes, "cpu_mgr", return_value=FakeMgr(ready=False)), \
             mock.patch.object(routes.urllib.request, "urlopen") as op:
            status, data = routes._router_openai({"model": "cpu:small", "messages": []})
        self.assertEqual(status, 503)
        self.assertIn("CPU model cpu:small is not loaded", data["error"]["message"])
        op.assert_not_called()

    def test_stream_is_rewritten_and_recorded_from_timings(self):
        lines = [b'data: {"model":"x","choices":[{"delta":{"content":"hi"}}]}\n',
                 b'data: {"model":"x","choices":[],"timings":' + json.dumps(TIMINGS).encode() + b'}\n',
                 b"data: [DONE]\n"]
        with mock.patch.object(routes.urllib.request, "urlopen",
                               return_value=FakeStream(lines)), \
             mock.patch.object(routes.stats.TRACKER, "record_usage") as rec:
            status, resp = routes._router_openai({"model": "cpu:small"}, stream=True)
            out = list(resp)
        self.assertEqual(status, 200)
        self.assertIn(b'"model": "cpu:small"', out[0])
        rec.assert_called_once_with("cpu:small", 10, 20, 0.8)

    def test_anthropic_keeps_cpu_ids(self):
        self.assertEqual(routes._resolve_anthropic_model("cpu:small"), "cpu:small")


if __name__ == "__main__":
    unittest.main()
