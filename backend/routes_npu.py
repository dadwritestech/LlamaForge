"""The NPU engine (AMD Ryzen AI, FastFlowLM).

Split out of routes.py like routes_vllm.py. Shared state and helpers stay
there and are reached as R.<name> at call time, so a test patching
routes.<name> still reaches this code; routes.py re-imports every handler
here for its route tables.
"""
import npu_probe

import routes as R


def get_npu_probe(req):
    return 200, npu_probe.detect(R.cfg())
