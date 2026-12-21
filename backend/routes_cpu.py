"""The CPU engine (llama-server on the CPU only).

Split out like routes_npu.py: shared state and helpers stay in routes.py and
are reached as R.<name> at call time; routes.py re-imports every handler here
for its route tables."""
import cpu_ctl, cpu_registry

import routes as R


def get_cpu_schema(req):
    return 200, R.cpu_schema()


def post_cpu_add(req):
    """Add an existing models.ini row to the CPU engine. The GGUF path is read
    from models.ini here; the request only names the row. Never starts anything."""
    mid = (req.body or {}).get("model")
    if not isinstance(mid, str) or not mid.strip():
        raise R.ApiError(400, "model is required")
    mid = mid.strip()
    ok, err = cpu_registry.add_from_ini(mid)
    if not ok:
        raise R.ApiError(400, err)
    return 200, {"ok": True, "id": cpu_ctl.PREFIX + mid}
