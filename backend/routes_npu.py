"""The NPU engine (AMD Ryzen AI, FastFlowLM).

Split out of routes.py like routes_vllm.py. Shared state and helpers stay
there and are reached as R.<name> at call time, so a test patching
routes.<name> still reaches this code; routes.py re-imports every handler
here for its route tables.
"""
import npu_probe, npu_registry

import routes as R


def get_npu_probe(req):
    return 200, npu_probe.detect(R.cfg())


def get_npu_schema(req):
    return 200, R.npu_schema()


def post_npu_add(req):
    """Register an FLM model tag by hand (M5 adds pull/list). Never runs flm."""
    tag = (req.body or {}).get("tag")
    if not npu_registry.valid_tag(tag):
        raise R.ApiError(400, "invalid model tag")
    npu_registry.upsert(tag, {})
    return 200, {"ok": True, "id": "npu:" + tag}
