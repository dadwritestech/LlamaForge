"""Pure helpers that let the panel's /v1 endpoints front a FastFlowLM server.

Callers address a model as "npu:<tag>"; FLM only knows "<tag>". This module
strips the prefix going in, restores it coming out (JSON and SSE), and lifts token
counts for stats (FLM's `usage` incl. decoding_speed_tps, or
llama-server's `timings` for the CPU engine). No I/O, no routes
import, so it is unit-testable."""
import json

PREFIX = "npu:"
DEFAULT_PORT = 8082


def is_npu(model):
    return isinstance(model, str) and model.startswith(PREFIX)


def target(cfg, body):
    """(base_url, body-with-bare-model). Never mutates `body`. Always loopback."""
    port = int((cfg or {}).get("npu_port") or DEFAULT_PORT)
    fwd = dict(body)
    fwd["model"] = body["model"][len(PREFIX):]
    return f"http://127.0.0.1:{port}", fwd


def rewrite_json(obj, public_id):
    if isinstance(obj, dict) and "model" in obj:
        return {**obj, "model": public_id}
    return obj


def _timings(obj):
    """(prompt, completion, decode_secs) from llama-server's `timings`, or None."""
    t = obj.get("timings")
    if not isinstance(t, dict) or "predicted_n" not in t:
        return None
    try:
        p = int(t.get("prompt_n") or 0) + int(t.get("cache_n") or 0)
        c = int(t["predicted_n"])
        secs = float(t.get("predicted_ms") or 0) / 1000.0
    except (TypeError, ValueError):
        return None
    return p, c, secs


def usage_of(obj):
    """(prompt_tokens, completion_tokens, decode_secs) or None.

    FastFlowLM sends `usage` with decoding_speed_tps. llama-server (the CPU
    engine) sends `usage` without a speed plus `timings` on a non-stream reply,
    and only `timings` on its last stream chunk."""
    if not isinstance(obj, dict):
        return None
    t = _timings(obj)
    u = obj.get("usage")
    if not isinstance(u, dict):
        return t
    try:
        p = int(u.get("prompt_tokens") or 0)
        c = int(u["completion_tokens"])
        tps = float(u.get("decoding_speed_tps") or 0)
    except (KeyError, TypeError, ValueError):
        return t
    if tps > 0:
        return p, c, c / tps
    return p, c, (t[2] if t else 0.0)


class StreamRewriter:
    """Wraps an open SSE response: yields bytes lines with `model` rewritten and
    calls record(public_id, prompt, completion, decode_secs) once when a usage
    chunk was seen — also if the client disconnects mid-stream (close())."""

    def __init__(self, resp, public_id, record):
        self._resp, self._id, self._record = resp, public_id, record
        self._usage, self._sent = None, False

    def __iter__(self):
        for line in self._resp:
            yield self._line(line)
        self._flush()

    def _line(self, line):
        if not line.startswith(b"data:"):
            return line
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            return line
        try:
            obj = json.loads(payload)
        except ValueError:
            return line
        u = usage_of(obj)
        if u:
            self._usage = u
        return b"data: " + json.dumps(rewrite_json(obj, self._id)).encode() + b"\n"

    def _flush(self):
        if self._usage and not self._sent:
            self._sent = True
            try:
                self._record(self._id, *self._usage)
            except Exception:
                pass                       # stats must never break a response

    def close(self):
        self._flush()
        if hasattr(self._resp, "close"):
            self._resp.close()
