import conftest_paths  # noqa: F401
import json, unittest

import npu_proxy


class BasicTests(unittest.TestCase):
    def test_is_npu(self):
        self.assertTrue(npu_proxy.is_npu("npu:llama3.2:1b"))
        for no in ("llama3", "", None, 5, "NPU:x", "xnpu:y"):
            self.assertFalse(npu_proxy.is_npu(no), no)

    def test_target_strips_prefix_and_points_at_loopback(self):
        base, body = npu_proxy.target({"npu_port": 8082},
                                      {"model": "npu:llama3.2:1b", "messages": [], "stream": True})
        self.assertEqual(base, "http://127.0.0.1:8082")
        self.assertEqual(body["model"], "llama3.2:1b")
        self.assertTrue(body["stream"])

    def test_target_does_not_mutate_input(self):
        src = {"model": "npu:m:1b"}
        npu_proxy.target({}, src)
        self.assertEqual(src["model"], "npu:m:1b")

    def test_target_default_port(self):
        self.assertEqual(npu_proxy.target({}, {"model": "npu:m"})[0], "http://127.0.0.1:8082")

    def test_rewrite_json_restores_prefix(self):
        out = npu_proxy.rewrite_json({"model": "m:1b", "choices": []}, "npu:m:1b")
        self.assertEqual(out["model"], "npu:m:1b")
        self.assertEqual(npu_proxy.rewrite_json({"error": "x"}, "npu:m:1b"), {"error": "x"})
        self.assertEqual(npu_proxy.rewrite_json("str", "npu:m"), "str")

    def test_usage_of(self):
        u = npu_proxy.usage_of({"usage": {"prompt_tokens": 10, "completion_tokens": 20,
                                          "decoding_speed_tps": 40.0}})
        self.assertEqual(u, (10, 20, 0.5))
        self.assertEqual(npu_proxy.usage_of({"usage": {"prompt_tokens": 3, "completion_tokens": 2}}),
                         (3, 2, 0.0))
        for bad in ({}, {"usage": None}, {"usage": {"completion_tokens": "x"}}, None, []):
            self.assertIsNone(npu_proxy.usage_of(bad), bad)


def _sse(*objs, done=True):
    lines = [b"data: " + json.dumps(o).encode() + b"\n" for o in objs]
    out = []
    for ln in lines:
        out += [ln, b"\n"]
    if done:
        out += [b"data: [DONE]\n", b"\n"]
    return out


class FakeResp:
    def __init__(self, lines):
        self.lines, self.closed = lines, False

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        self.closed = True


class StreamTests(unittest.TestCase):
    def test_rewrites_model_and_records_usage_once(self):
        got = []
        resp = FakeResp(_sse(
            {"model": "m:1b", "choices": [{"delta": {"content": "hi"}}]},
            {"model": "m:1b", "choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 8,
                                                       "decoding_speed_tps": 16.0}}))
        rw = npu_proxy.StreamRewriter(resp, "npu:m:1b", lambda *a: got.append(a))
        out = b"".join(rw)
        rw.close()
        self.assertIn(b'"model": "npu:m:1b"', out)
        self.assertNotIn(b'"model": "m:1b"', out)
        self.assertIn(b"data: [DONE]", out)
        self.assertEqual(got, [("npu:m:1b", 4, 8, 0.5)])
        self.assertTrue(resp.closed)

    def test_non_json_and_comment_lines_pass_through(self):
        resp = FakeResp([b": keepalive\n", b"\n", b"data: not-json\n", b"\n"])
        out = b"".join(npu_proxy.StreamRewriter(resp, "npu:m", lambda *a: None))
        self.assertEqual(out, b": keepalive\n\ndata: not-json\n\n")

    def test_usage_recorded_even_if_client_closes_early(self):
        got = []
        resp = FakeResp(_sse({"model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 2}},
                             done=False))
        rw = npu_proxy.StreamRewriter(resp, "npu:m", lambda *a: got.append(a))
        next(iter(rw))
        rw.close()
        self.assertEqual(got, [("npu:m", 1, 2, 0.0)])

    def test_recorder_exception_never_breaks_the_stream(self):
        def boom(*a):
            raise RuntimeError("x")
        resp = FakeResp(_sse({"model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 2}}))
        out = b"".join(npu_proxy.StreamRewriter(resp, "npu:m", boom))
        self.assertIn(b"[DONE]", out)


if __name__ == "__main__":
    unittest.main()
