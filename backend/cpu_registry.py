"""Registry for CPU-engine models: `cpu_models.json` in the data root
(paths.data: the repo root unless --data-dir / LLAMAFORGE_DATA_DIR moves it).

    {"*": {global default knobs},
     "<models.ini id>": {"model": "<absolute .gguf path>", "settings": {}}}

Entries are only ever created from an existing models.ini section, whose
`model` path is copied here server-side: a request names an ini id, never a
file. The row id is "cpu:" + key. Storage reuses npu_registry's locked,
atomic helpers. Pure stdlib."""
import os

import config, npu_registry, paths

DEFAULT_PATH = paths.data("cpu_models.json")


def _p(path):
    return path or DEFAULT_PATH


def load(path=None):
    return npu_registry.load(_p(path))


def models(path=None):
    return npu_registry.models(_p(path))


def set_settings(key, updates, path=None):
    return npu_registry.set_settings(key, updates, _p(path))


def effective_settings(key, path=None):
    return npu_registry.effective_settings(key, _p(path))


def remove(key, path=None):
    return npu_registry.remove(key, _p(path))


def model_path(key, path=None):
    entry = load(path).get(key)
    return entry.get("model") if isinstance(entry, dict) else None


def add_from_ini(ini_id, ini=None, path=None):
    """(ok, error). Register models.ini section `ini_id` for the CPU engine."""
    if not npu_registry.valid_tag(ini_id):
        return False, "invalid model id"
    ini = ini or config.ini_path()
    sec = config.read_sections(ini).get(ini_id)
    if not isinstance(sec, dict):
        return False, f"{ini_id} is not in models.ini"
    raw = (sec.get("model") or "").strip().strip('"')
    if not raw:
        return False, f"{ini_id} has no model path in models.ini"
    gguf = os.path.expanduser(raw)
    if not os.path.isabs(gguf):
        gguf = os.path.join(os.path.dirname(os.path.abspath(ini)), gguf)
    gguf = os.path.normpath(gguf)
    if not (gguf.lower().endswith(".gguf") and os.path.isfile(gguf)):
        return False, f"GGUF not found: {gguf}"
    npu_registry.upsert(ini_id, {"model": gguf}, _p(path))
    return True, ""
