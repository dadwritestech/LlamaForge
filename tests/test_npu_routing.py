import conftest_paths  # noqa: F401
import io, json, unittest
from unittest import mock

import routes


class FakeMgr:
    def __init__(self, ready=True):
        self.ready = ready

    def is_ready(self, mid):
        return self.ready


class FakeHTTP:
    """What urllib.request.urlopen returns as a context manager (non-stream)."""
    def __init__(self, payload, status=200):
        self.status, self._buf = status, io.BytesIO(json.dumps(payload).encode())

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class NpuRouteTests(unittest.TestCase):
    def setUp(self):
        self._cfg = mock.patch.object(routes, "cfg", return_value={
            "npu_port": 8082, "router_port": 8080, "router_api_key": "SECRET",
            "router_host": "127.0.0.1"})
        self._cfg.start()
        self._mgr = mock.patch.object(routes, "npu_mgr", return_value=FakeMgr())
        self._mgr.start()

    def tearDown(self):
        self._mgr.stop()
        self._cfg.stop()

    def _capture(self, payload=None):
        seen = {}

        def fake_urlopen(req, timeout=0):
            seen["url"], seen["body"] = req.full_url, json.loads(req.data.decode())
            seen["headers"] = {k.lower(): v for k, v in req.header_items()}
            return FakeHTTP(payload or {"model": "m:1b", "choices": [],
                                        "usage": {"prompt_tokens": 2, "completion_tokens": 4,
                                                  "decoding_speed_tps": 8.0}})
        return seen, fake_urlopen

    def test_nonstream_goes_to_flm_with_bare_model_and_no_router_key(self):
        seen, fake = self._capture()
        with mock.patch.object(routes.urllib.request, "urlopen", fake), \
             mock.patch.object(routes.stats.TRACKER, "record_usage") as rec:
            status, data = routes._router_openai({"model": "npu:m:1b", "messages": []})
        self.assertEqual(status, 200)
        self.assertEqual(seen["url"], "http://127.0.0.1:8082/v1/chat/completions")
        self.assertEqual(seen["body"]["model"], "m:1b")
        self.assertNotIn("authorization", seen["headers"])        # router key must not leak
        self.assertEqual(data["model"], "npu:m:1b")
        rec.assert_called_once_with("npu:m:1b", 2, 4, 0.5)

    def test_not_loaded_is_503_with_clear_message(self):
        with mock.patch.object(routes, "npu_mgr", return_value=FakeMgr(ready=False)), \
             mock.patch.object(routes.urllib.request, "urlopen") as op:
            status, data = routes._router_openai({"model": "npu:m:1b", "messages": []})
        self.assertEqual(status, 503)
        self.assertIn("not loaded", data["error"]["message"])
        op.assert_not_called()

    def test_non_npu_still_uses_router_with_key(self):
        seen, fake = self._capture({"model": "qwen", "choices": []})
        with mock.patch.object(routes.urllib.request, "urlopen", fake), \
             mock.patch.object(routes, "router_base", return_value="http://127.0.0.1:8080"), \
             mock.patch.object(routes.network_policy, "effective_key", return_value="SECRET"):
            status, data = routes._router_openai({"model": "qwen", "messages": []})
        self.assertEqual(seen["url"], "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(seen["headers"]["authorization"], "Bearer SECRET")
        self.assertEqual(data["model"], "qwen")

    def test_stream_returns_rewriter(self):
        lines = [b'data: {"model": "m:1b", "choices": []}\n', b"\n", b"data: [DONE]\n", b"\n"]

        class R:
            status = 200

            def __iter__(self):
                return iter(lines)

            def close(self):
                pass
        with mock.patch.object(routes.urllib.request, "urlopen", return_value=R()):
            status, resp = routes._router_openai({"model": "npu:m:1b"}, stream=True)
        self.assertEqual(status, 200)
        self.assertIn(b"npu:m:1b", b"".join(resp))

    def test_anthropic_model_resolution_keeps_npu_ids(self):
        self.assertEqual(routes._resolve_anthropic_model("npu:m:1b"), "npu:m:1b")


if __name__ == "__main__":
    unittest.main()
