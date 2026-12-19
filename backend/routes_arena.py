"""The arena: blind side-by-side rounds between two local models.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import arena, backends, rigcard, slotctl, time

import routes as R


def _arena_models():
    """Chat models the arena can pit against each other: llama.cpp-family rows
    that aren't embedding or reranking models."""
    return sorted({r["id"] for r in R.REGISTRY.state().get("models", [])
                   if r.get("id") and r.get("backend") in backends.LLAMA_FAMILY
                   and R._retrieval_kind(r) == "chat"})


def _gpu_short_names():
    """GPU names for the share cards ("RTX 5080"); empty when nvidia-smi can't say."""
    try:
        return [rigcard._short_gpu(g["name"]) for g in R._GPU_TELEMETRY.get() or []
                if isinstance(g, dict) and not g.get("error") and g.get("name")]
    except Exception:
        return []


def get_arena(req):
    """The blind arena: models it can use and the local Elo board."""
    board = arena.load()
    gpus = _gpu_short_names()
    return 200, {"models": _arena_models(), "board": arena.leaderboard(board),
                 "games": board.get("games", 0), "markdown": arena.markdown(board), "gpus": gpus}


def post_arena_pair(req):
    """Two different chat models at random, for a "surprise me" round."""
    try:
        a, b = arena.pick_two(_arena_models(), R._ARENA_RNG)
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"a": a, "b": b}


def _ensure_loaded(mid):
    """Load `mid` if it isn't up, first dropping what earlier arena rounds or proving
    runs loaded themselves (never a model the user had up). Raises RuntimeError."""
    if (R._model_status(mid) or {}).get("value") in slotctl.RUNNING:
        return
    for other in sorted(R._ARENA_LOADED - {mid}):
        if (R._model_status(other) or {}).get("value") in slotctl.RUNNING:
            R._unload_and_wait(other)
        R._ARENA_LOADED.discard(other)
    main = R.SLOTS._main()
    R._load_and_wait(mid, "main" if main in (None, "", mid) else "worker")
    R._ARENA_LOADED.add(mid)


def post_arena_answer(req):
    """One side of a round: load the model if it isn't up (one at a time, as
    any load does), then ask it the prompt. Answers come back as plain text;
    the UI escapes them, model output never becomes markup."""
    mid = req.body.get("model")
    if mid not in _arena_models():
        raise R.ApiError(400, f"not a chat model here: {mid}")
    try:
        body = arena.request_body(mid, req.body.get("prompt"))
    except ValueError as e:
        raise R.ApiError(400, str(e))
    if R.PROVING.status()["running"]:
        raise R.ApiError(409, "a proving run is using the GPUs; wait for it or cancel it")
    try:
        _ensure_loaded(mid)
    except RuntimeError as e:
        raise R.ApiError(409, f"couldn't load {mid}: {e}")
    t0 = time.time()
    code, res = R._router_openai(body, base=R._model_base(mid))
    if code != 200:
        raise R.ApiError(502, R._router_error(res, f"{mid} didn't answer (HTTP {code})"))
    out = arena.reply(res)
    out["seconds"] = round(time.time() - t0, 1)
    return 200, out


def post_arena_vote(req):
    b = req.body
    try:
        board = arena.vote(None, b.get("a"), b.get("b"), b.get("winner"))
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"board": arena.leaderboard(board), "games": board["games"],
                 "markdown": arena.markdown(board)}


def post_arena_reset(req):
    arena.reset()
    return get_arena(req)
