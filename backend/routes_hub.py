"""Hugging Face search, downloads and the VRAM predictor.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import config, hub, os, vllm_registry, vram_predict

import routes as R


def get_hub_progress(req):
    return 200, R.DOWNLOADS.progress()


def post_hub_search(req):
    try:
        res = hub.search(req.body.get("query", ""), req.body.get("sort", "downloads"))
        inst = R.installed_repos(res, config.read_sections(),
                               vllm_registry.models() if R.VLLM_SUPPORTED else [])
        total, used = R.vram_snapshot_mib()
        return 200, {"results": res, "vram_mib": total, "vram_used_mib": used, "installed": inst}
    except Exception as e:
        return 200, {"error": str(e), "results": []}


def post_hub_files(req):
    try:
        repo = req.body.get("repo", "")
        listing = hub.files(repo, R.total_vram_mib())
        c = R.cfg()
        if c.get("vram_predict_enabled", True):
            hw = vram_predict.build_hardware(c)
            for f in listing.get("files", []):
                f["predict"] = vram_predict.predict_remote(
                    repo=repo, gguf_file=f.get("path"), size_bytes=f.get("size"),
                    cfg=c, hw=hw)
                # Prefer the offload-aware label over hub._fit()'s size-only
                # guess; keep the naive value only when physics can't decide.
                label = vram_predict.fit_label(f["predict"])
                if label != "unknown":
                    f["fit"] = label
        return 200, listing
    except Exception as e:
        return 200, {"error": str(e), "files": [], "mmproj": [], "mtp": []}


def post_vram_predict(req):
    """Standalone 'will it run?' estimate for a repo + quant (Discover-independent).
    For GGUF repos whose config.json lacks geometry, fall back to the matching (or
    largest) GGUF file's size so the estimate still resolves instead of going unknown."""
    b = req.body or {}
    repo = b.get("repo", "")
    if not repo:
        return 200, {"error": "repo is required"}
    quant = b.get("quant", "q4_k_m")
    gguf_file = b.get("gguf_file")
    size_bytes = None
    try:
        ggufs = hub.files(repo, 0).get("files", [])
        if ggufs:
            qkey = quant.replace("_", "").replace("-", "").lower()
            match = next((f for f in ggufs
                          if qkey in f.get("path", "").replace("_", "").replace("-", "").lower()),
                         None)
            chosen = match or max(ggufs, key=lambda f: f.get("size", 0))
            size_bytes = chosen.get("size")
            gguf_file = gguf_file or chosen.get("path")
    except Exception:
        pass
    out = vram_predict.predict_remote(repo=repo, quant=quant, gguf_file=gguf_file,
                                      size_bytes=size_bytes, cfg=R.cfg())
    return 200, out


def post_hub_download(req):
    repo   = req.body.get("repo", "")
    first  = req.body.get("path", "")
    shards = int(req.body.get("shards", 1))
    paths  = hub.shard_paths(first, shards)
    if req.body.get("mmproj"):
        paths.append(req.body["mmproj"])
    if req.body.get("mtp"):
        paths.append(req.body["mtp"])
    dest = os.path.join(R.download_dir(), repo.replace("/", "--"))
    ok = R.DOWNLOADS.start(repo, paths, dest)
    return 200, {"started": ok, "dest": dest}


def post_hub_cancel(req):
    return 200, {"ok": R.DOWNLOADS.cancel()}


def post_hub_pause(req):
    return 200, {"ok": R.DOWNLOADS.pause()}


def post_hub_resume(req):
    return 200, {"ok": R.DOWNLOADS.resume()}


def _register_download(path):
    """Register a finished download (and its folder's shards/mmproj) in
    models.ini. Returns the model ids added, the downloaded file's first so
    "Load & Chat" loads what was just fetched."""
    folder = os.path.dirname(path)
    entries = R._register_ggufs_beside(
        [os.path.join(folder, f) for f in os.listdir(folder)
         if f.lower().endswith(".gguf")])
    same = lambda e: os.path.normcase(os.path.abspath(e["model"])) == os.path.normcase(os.path.abspath(path))
    return [e["id"] for e in sorted(entries, key=lambda e: not same(e))]


def post_hub_add(req):
    """Register a finished download in models.ini (kept for older panels;
    downloads now register themselves when they finish)."""
    path = req.body.get("path", "")
    if not path or not os.path.exists(path):
        raise R.ApiError(400, "file not found")
    return 200, {"ok": True, "added": _register_download(path)}
