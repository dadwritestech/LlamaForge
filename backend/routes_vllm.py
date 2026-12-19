"""The vLLM engine (WSL2, Windows only).

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import config, vllm_hub, vllm_registry, vllm_setup, wsl

import routes as R


def get_vllm_log(req):
    return 200, {"log": R.vllm_log_tail(400)}


def get_vllm_setup(req):
    c = R.cfg()
    distro = c.get("wsl_distro") or wsl.default_distro()
    s = vllm_setup.status(distro)
    s["supported"] = True
    s["setup_job"] = R.VLLM_SETUP_JOB.progress()
    s["setup_log"] = R.VLLM_SETUP_JOB.tail(300)
    return 200, s


def get_vllm_schema(req):
    return 200, R.vllm_schema()


def get_vllm_version(req):
    c = R.cfg()
    distro = c.get("wsl_distro") or wsl.default_distro()
    return 200, {
        "installed": vllm_setup._vllm_version(distro),
        "latest": vllm_setup.latest_pypi_version(force=req.flag("force")),
    }


def get_vllm_hub_progress(req):
    return 200, R.vllm_dl().progress()


def post_vllm_load(req):
    mid = req.body.get("model", "")
    ok, err = R.REGISTRY.get("vllm").load(mid)
    return (200 if ok else 400), {"ok": ok, "error": err}


def post_vllm_unload(req):
    R.REGISTRY.get("vllm").unload(req.body.get("model", ""))
    return 200, {"ok": True}


def post_vllm_setup_install(req):
    c = R.cfg()
    distro = req.body.get("distro") or c.get("wsl_distro") or wsl.default_distro()
    if req.body.get("distro"):
        config.update({"wsl_distro": req.body["distro"]})
    ok = R.VLLM_SETUP_JOB.start(vllm_setup.install_script(), distro)
    return 200, {"started": ok}


def post_vllm_save(req):
    out = R.REGISTRY.get("vllm").save(req.body.get("model", ""),
                                    req.body.get("settings", {}))
    return 200, {"ok": True, "restarted": out["restarted"]}


def post_vllm_update(req):
    c = R.cfg()
    distro = c.get("wsl_distro") or wsl.default_distro()
    ok = R.VLLM_SETUP_JOB.start(vllm_setup.update_script(), distro)
    return 200, {"started": ok}


def post_vllm_hub_search(req):
    try:
        res = vllm_hub.search(req.body.get("query", ""), req.body.get("sort", "downloads"))
        inst = R.installed_repos(res, {}, vllm_registry.models())
        total, used = R.vram_snapshot_mib()
        return 200, {"results": res, "vram_mib": total, "vram_used_mib": used, "installed": inst}
    except Exception as e:
        return 200, {"error": str(e), "results": []}


def post_vllm_hub_info(req):
    try:
        return 200, vllm_hub.repo_info(req.body.get("repo", ""), R.total_vram_mib())
    except Exception as e:
        return 200, {"error": str(e)}


def post_vllm_hub_download(req):
    repo = req.body.get("repo", "")
    info = {}
    try:
        info = vllm_hub.repo_info(repo, R.total_vram_mib())
    except Exception:
        pass
    ok = R.vllm_dl().start(repo, int(req.body.get("size_bytes") or info.get("size_bytes") or 0))
    return 200, {"started": ok}


def post_vllm_hub_register(req):
    repo = req.body.get("repo", "")
    try:
        wsl_path = R.vllm_dl().wsl_path(repo)
    except ValueError as e:
        raise R.ApiError(400, str(e))
    vllm_registry.upsert(repo, {
        "repo": repo, "wsl_path": wsl_path,
        "size_bytes": int(req.body.get("size_bytes") or 0),
        "quant": req.body.get("quant", "")})
    return 200, {"ok": True, "added": repo}


def post_vllm_delete(req):
    ok, err = R.REGISTRY.get("vllm").delete(req.body.get("model", ""))
    return (200 if ok else 500), {"ok": ok, "error": err}
