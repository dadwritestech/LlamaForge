"""The local Batch API (/v1/files, /v1/batches) and the Stats Batches card.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import batchapi, batchrun, os

import routes as R


def _batch_busy():
    """Another run holds the GPUs: a batch waits rather than fight it."""
    forge = vars(R).get("FORGE")
    return bool(R.PROVING.status().get("running") or R.PRBENCH.status().get("running")
                or R.PRTRY.status().get("running") or (forge is not None and forge.runner.running()))


def _batch_send(body):
    code, res = R._router_openai(body, base=R._model_base(body.get("model") or ""))
    if code == 599:                     # never reached the router
        raise OSError(R._router_error(res, "router unreachable"))
    return code, res


def _batch_ensure(mid):
    if mid:
        R._ensure_loaded(mid)


def _batch_auth(req):
    if not R._shim_auth_ok(req.headers):
        raise R.ApiError(401, "invalid key")


def _oai(fn):
    """OpenAI-shaped errors ({error: {message, type}}) for the /v1 batch routes."""
    def wrapped(req):
        try:
            _batch_auth(req)
            return fn(req)
        except R.ApiError as e:
            kind = "authentication_error" if e.status == 401 else "invalid_request_error"
            return R._openai_err(e.status, e.message, kind)
        except LookupError as e:
            return R._openai_err(404, str(e).strip("'\""), "invalid_request_error")
        except ValueError as e:
            return R._openai_err(400, str(e), "invalid_request_error")
    return wrapped


def _tail_id(req, prefix, kind, suffix=""):
    """/v1/files/<id>[suffix] -> id, or 404."""
    rest = req.path[len(prefix):]
    if suffix:
        if not rest.endswith(suffix):
            raise R.ApiError(404, "not found")
        rest = rest[:-len(suffix)]
    if not batchapi.valid_id(rest, kind):
        raise R.ApiError(404, "not found")
    return rest


@_oai
def post_v1_files(req):
    b = req.body
    if "_multipart" in b:               # an SDK upload (server.py lets only this path through)
        up = batchapi.parse_multipart(b.get("_ctype"), b["_multipart"])
        name, purpose, data = up["filename"], up["purpose"], up["content"]
    else:                               # the panel's own page posts JSON
        if not isinstance(b.get("content"), str):
            raise ValueError("content must be the file's text")
        name = os.path.basename(str(b.get("filename") or "upload.jsonl").replace("\\", "/")) or "upload.jsonl"
        purpose, data = b.get("purpose"), b["content"].encode("utf-8")
    return 200, R.BATCHES.store.add_file(name, purpose, data)


@_oai
def get_v1_files(req):
    return 200, {"object": "list", "data": R.BATCHES.store.files(), "has_more": False}


@_oai
def get_v1_file_item(req):
    if req.path.endswith("/content"):
        fid = _tail_id(req, "/v1/files/", "file", "/content")
        data = R.BATCHES.store.content(fid)
        if data is None:
            raise LookupError(f"no such file: {fid}")
        return 200, data, "application/jsonl"
    fid = _tail_id(req, "/v1/files/", "file")
    f = R.BATCHES.store.file(fid)
    if not f:
        raise LookupError(f"no such file: {fid}")
    return 200, f


@_oai
def delete_v1_file(req):
    fid = _tail_id(req, "/v1/files/", "file")
    if not R.BATCHES.store.file(fid):
        raise LookupError(f"no such file: {fid}")
    reader = next((b["id"] for b in R.BATCHES.store.batches()
                   if b["input_file_id"] == fid and not batchapi.is_done(b)), None)
    if reader:
        raise ValueError(f"{reader} is still reading this file; cancel it first")
    R.BATCHES.store.remove_file(fid)
    return 200, {"id": fid, "object": "file", "deleted": True}


@_oai
def post_v1_batches(req):
    b = req.body
    batch = R.BATCHES.create(b.get("input_file_id"), b.get("endpoint"), b.get("completion_window"),
                           metadata=b.get("metadata"), when=b.get("when") or "now")
    return 200, batchapi.batch_object(batch)


@_oai
def get_v1_batches(req):
    return 200, {"object": "list", "data": [batchapi.batch_object(b) for b in R.BATCHES.store.batches()],
                 "has_more": False}


@_oai
def get_v1_batch_item(req):
    bid = _tail_id(req, "/v1/batches/", "batch")
    b = R.BATCHES.store.batch(bid)
    if not b:
        raise LookupError(f"no such batch: {bid}")
    return 200, batchapi.batch_object(b)


@_oai
def post_v1_batch_cancel(req):
    return 200, R.BATCHES.cancel(_tail_id(req, "/v1/batches/", "batch", "/cancel"))


# ---- the Batches card on Stats. Panel-guarded like every /api route, so the
# page needs no router key even when /v1 is exposed with one.
def _panel_batch(fn):
    def wrapped(req):
        try:
            return fn(req)
        except LookupError as e:
            raise R.ApiError(404, str(e).strip("'\""))
        except ValueError as e:
            raise R.ApiError(400, str(e))
    return wrapped


@_panel_batch
def get_batch_state(req):
    names = {f["id"]: f["filename"] for f in R.BATCHES.store.files()}
    out = []
    for b in R.BATCHES.store.batches():
        o = batchapi.batch_object(b)
        o.update(when=b.get("when", "now"), input_filename=names.get(b["input_file_id"], ""))
        out.append(o)
    return 200, {"batches": out, "files": R.BATCHES.store.files(),
                 "quiet_minutes": batchrun.QUIET_SECS // 60}


@_panel_batch
def post_batch_run(req):
    """Upload a .jsonl and start a batch on it, in one go."""
    b = req.body
    if not isinstance(b.get("content"), str):
        raise ValueError("content must be the file's text")
    name = os.path.basename(str(b.get("filename") or "batch.jsonl").replace("\\", "/")) or "batch.jsonl"
    f = R.BATCHES.store.add_file(name, "batch", b["content"].encode("utf-8"))
    try:
        batch = R.BATCHES.create(f["id"], "/v1/chat/completions", "24h", when=b.get("when") or "now")
    except (LookupError, ValueError):
        R.BATCHES.store.remove_file(f["id"])          # don't keep a file nothing will read
        raise
    o = batchapi.batch_object(batch)
    o.update(when=batch["when"], input_filename=name)
    return 200, o


@_panel_batch
def post_batch_cancel(req):
    return 200, R.BATCHES.cancel(str(req.body.get("id") or ""))


@_panel_batch
def post_batch_remove(req):
    R.BATCHES.remove(str(req.body.get("id") or ""))
    return 200, {"ok": True}


@_panel_batch
def get_batch_file(req):
    fid = req.qs.get("id", "")
    data = R.BATCHES.store.content(fid)
    if data is None:
        raise LookupError(f"no such file: {fid}")
    return 200, data, "application/jsonl"
