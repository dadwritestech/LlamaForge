"""The Anthropic Messages shim: /v1/messages on top of the router's OpenAI API.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import anthropic_shim, cpu_ctl, npu_proxy, wiki

import routes as R


def _resolve_anthropic_model(requested):
    if npu_proxy.is_npu(requested) or cpu_ctl.is_cpu(requested):
        return requested
    ids = {m.get("id") for m in R.model_state().get("models", [])}
    if requested in ids:
        return requested
    return R.cfg().get("anthropic_default_model") or requested


def _shim_auth_ok(headers):
    c = R.cfg()
    if c.get("router_host", "127.0.0.1") == "127.0.0.1":
        return True
    key = c.get("router_api_key", "")
    if not key:
        return True
    if headers.get("x-api-key") == key:
        return True
    return headers.get("authorization", "") == f"Bearer {key}"


def _inject_openai_system(body, composed):
    if not composed:
        return body
    msgs = list(body.get("messages") or [])
    if msgs and msgs[0].get("role") == "system":
        merged = composed + "\n\n" + (msgs[0].get("content") or "")
        msgs = [{"role": "system", "content": merged}] + msgs[1:]
    else:
        msgs = [{"role": "system", "content": composed}] + msgs
    return {**body, "messages": msgs}


def _inject_anthropic_system(body, composed):
    if not composed:
        return body
    sys = body.get("system")
    if isinstance(sys, str) and sys:
        return {**body, "system": composed + "\n\n" + sys}
    if isinstance(sys, list):
        return {**body, "system": [{"type": "text", "text": composed}] + sys}
    return {**body, "system": composed}


def _anthropic_messages(body, headers):
    """Non-streaming /v1/messages: returns (status, anthropic_json)."""
    model = _resolve_anthropic_model(body.get("model", ""))
    body = _inject_anthropic_system(body, wiki.compose(wiki.active_profile(model)))
    oai = anthropic_shim.to_openai_request({**body, "model": model, "stream": False})
    status, data = R._router_openai(oai, stream=False)
    if status >= 400:
        msg = data.get("error") if isinstance(data, dict) else str(data)
        if isinstance(msg, dict):
            msg = msg.get("message", "upstream error")
        return anthropic_shim.anthropic_error(status,
            anthropic_shim.error_type_for_status(status), msg or "upstream error")
    return 200, anthropic_shim.to_anthropic_response(data, model)


def _write_anthropic_stream(write, model, status, resp):
    """Translate a router streaming response into Anthropic SSE and write it.
    `resp` is either an open urllib response (status < 400, iterate for lines)
    or an error dict (status >= 400). `write(bytes)` sends to the client."""
    if status >= 400:
        msg = resp.get("error") if isinstance(resp, dict) else str(resp)
        if isinstance(msg, dict):
            msg = msg.get("message", "upstream error")
        write(anthropic_shim._sse("error", {"type": "error", "error": {
            "type": anthropic_shim.error_type_for_status(status),
            "message": msg or "upstream error"}}))
        return
    for event in anthropic_shim.stream_anthropic_events(resp, model):
        write(event)


def post_count_tokens(req):
    if not R.cfg().get("anthropic_shim_enabled", True):
        raise R.ApiError(404, "not found")
    if not _shim_auth_ok(req.headers):
        st, err = anthropic_shim.anthropic_error(401, "authentication_error",
                                                 "invalid x-api-key")
        return st, err
    return 200, {"input_tokens": anthropic_shim.count_tokens_estimate(req.body)}
