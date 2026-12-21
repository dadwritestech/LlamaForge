"""Wiring clients and coding agents to a loaded model.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import agentsetup, backends, clientsetup, network_policy, os, osplat, router_ctl

import routes as R


def _truthy(v):
    return str(v or "").strip().lower() in ("true", "1", "on", "yes")


def _retrieval_kind(row):
    """'rerank' / 'embed' / 'chat' from the flags a model row runs with."""
    s = (row or {}).get("settings") or {}
    if _truthy(s.get("reranking")) or _truthy(s.get("rerank")):
        return "rerank"
    if _truthy(s.get("embeddings")) or _truthy(s.get("embedding")):
        return "embed"
    return "chat"


def _resolve_model_row(mid, hint=""):
    if not isinstance(mid, str) or not mid.strip():
        raise R.ApiError(400, "model is required")
    mid = mid.strip()
    if not isinstance(hint, str):
        raise R.ApiError(400, "backend must be a string")
    if hint in backends.LLAMA_FAMILY:
        hint = R.REGISTRY.active_engine()
    elif hint and hint not in ("vllm", "npu", "cpu"):
        raise R.ApiError(400, f"unknown backend: {hint}")

    rows = [row for row in R.REGISTRY.state().get("models", [])
            if row.get("id") == mid]
    if hint:
        rows = [row for row in rows if row.get("backend") == hint]
    if not rows:
        raise R.ApiError(400, f"unknown model/backend: {mid}/{hint or 'unspecified'}")
    if len(rows) != 1:
        raise R.ApiError(409, f"model ownership is ambiguous; supply backend for {mid}")
    return rows[0], rows[0].get("backend", "")


def _llama_client_endpoint(c):
    assessment = network_policy.assess(
        c.get("router_host", "127.0.0.1"), c.get("router_api_key", ""))
    if assessment.access_scope == "local":
        host = "127.0.0.1"
    elif assessment.access_scope == "lan":
        host = router_ctl.lan_ip()
        if not host:
            raise R.ApiError(503, "LAN IP is not available; use local-only or repair networking")
    else:
        raise R.ApiError(409, "repair the legacy Network Access configuration first")
    return f"http://{host}:{c['router_port']}"


def post_client_config(req):
    body = req.body or {}
    unknown = set(body) - {"model", "backend"}
    if unknown:
        raise R.ApiError(400, "unsupported client-config fields: " + ", ".join(sorted(unknown)))
    row, backend = _resolve_model_row(body.get("model"), body.get("backend", ""))
    c = R.cfg()
    if backend in backends.LLAMA_FAMILY and row.get("process"):
        endpoint = row["endpoint"]          # its own build's process: this machine only
        api_key = network_policy.effective_key(c)
    elif backend in backends.LLAMA_FAMILY:
        endpoint = _llama_client_endpoint(c)
        api_key = network_policy.effective_key(c)
    elif backend == "vllm":
        live = next((item for item in R.vllm_mgr().status()
                     if item.get("model_id") == row["id"]
                     and item.get("state") == "ready"), None)
        if not live or not live.get("endpoint"):
            raise R.ApiError(400, f"vLLM model {row['id']} is not ready; load it first")
        endpoint = live["endpoint"]
        api_key = ""
    else:
        raise R.ApiError(400, f"unsupported backend: {backend}")
    shell = "powershell" if osplat.IS_WIN else "posix"
    try:
        out = clientsetup.generate(endpoint, api_key, row["id"], backend, shell,
                                   kind=_retrieval_kind(row))
    except Exception:
        raise R.ApiError(500, "client configuration could not be generated") from None
    out["model_loaded"] = row.get("status") == "loaded"
    return 200, out


def _resolve_agent_request(body):
    if not isinstance(body, dict):
        raise R.ApiError(400, "agent configuration must be an object")
    allowed = {"agent", "model", "backend", "small", "inject"}
    unknown = set(body) - allowed
    if unknown:
        raise R.ApiError(400, "unsupported agent-config fields: " + ", ".join(sorted(unknown)))
    agent = body.get("agent", "")
    if not isinstance(agent, str):
        raise R.ApiError(400, "agent must be a string")
    if agent not in agentsetup.AGENTS:
        raise R.ApiError(400, f"unknown agent: {agent}")
    inject = body.get("inject")
    if not isinstance(inject, bool):
        raise R.ApiError(400, "inject must be a boolean")
    if agent == "claude-code" and inject:
        raise R.ApiError(400, "Claude Code always uses the local Anthropic endpoint")

    backend = body.get("backend", "")
    active = R.REGISTRY.active_engine()
    if backend != active or backend not in backends.LLAMA_FAMILY:
        raise R.ApiError(400, f"agent setup requires the active llama backend: {active}")
    row, resolved_backend = _resolve_model_row(body.get("model"), backend)
    if resolved_backend != active:
        raise R.ApiError(400, f"model is not owned by active backend: {row['id']}")

    small = body.get("small", "")
    if not isinstance(small, str):
        raise R.ApiError(400, "small must be a model id")
    small = small or None
    if small and agent != "claude-code":
        raise R.ApiError(400, "small is only supported for Claude Code")
    if small:
        small_row, small_backend = _resolve_model_row(small, backend)
        if small_backend != active:
            raise R.ApiError(400, f"small model is not owned by active backend: {small_row['id']}")
        small = small_row["id"]

    c = R.cfg()
    return {
        "agent": agent,
        "model": row["id"],
        "backend": active,
        "small": small,
        "inject": inject,
        "endpoint": R._agent_endpoint_for(agent, inject, c),
        "api_key": network_policy.effective_key(c),
    }


def post_agent_config(req):
    target = _resolve_agent_request(req.body)
    try:
        out = agentsetup.generate(
            target["agent"], target["endpoint"], target["api_key"],
            target["model"], target["small"], target["inject"])
    except Exception:
        raise R.ApiError(500, "agent configuration could not be generated") from None
    return 200, out


def post_agent_apply(req):
    target = _resolve_agent_request(req.body if req.body is not None else {})
    try:
        out = agentsetup.apply(
            target["agent"], os.path.expanduser("~"), target["endpoint"],
            target["api_key"], target["model"], target["small"])
    except Exception:
        raise R.ApiError(500, "agent configuration could not be applied") from None
    return 200, out
