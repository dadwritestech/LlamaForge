"""Registry for NPU (FastFlowLM) models — `npu_models.json` in the data root
(paths.data: the repo root unless --data-dir / LLAMAFORGE_DATA_DIR moves it).

    {"*": {global default knobs},
     "<flm-tag>": {size_bytes, settings{}}}

The key is FLM's own model tag (e.g. "llama3.2:1b"); the dashboard row id is
"npu:" + tag. Pure stdlib; same locking/atomic-write rules as vllm_registry."""
import json, os, re, threading

import atomicio
import paths

DEFAULT_PATH = paths.data("npu_models.json")
_LOCK = threading.RLock()
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}$")


def valid_tag(tag):
    return isinstance(tag, str) and bool(_TAG_RE.match(tag)) and ".." not in tag


def _path(path):
    return path or DEFAULT_PATH


def load(path=None):
    p = _path(path)
    try:
        with open(p, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {"*": {}}
    if not isinstance(data, dict):
        return {"*": {}}
    if not isinstance(data.get("*"), dict):
        data["*"] = {}
    return data


def save(data, path=None):
    with _LOCK:
        atomicio.write_json(_path(path), data)
    return data


def models(path=None):
    return sorted(k for k, v in load(path).items() if k != "*" and isinstance(v, dict))


def upsert(tag, fields, path=None):
    with _LOCK:
        data = load(path)
        entry = data.get(tag) if isinstance(data.get(tag), dict) else {}
        entry.update(fields)
        entry.setdefault("settings", {})
        data[tag] = entry
        return save(data, path)


def set_settings(tag, updates, path=None):
    """Merge knob updates; an empty value deletes that knob."""
    with _LOCK:
        data = load(path)
        entry = data.get(tag) if isinstance(data.get(tag), dict) else {"settings": {}}
        settings = dict(entry.get("settings") or {})
        for k, v in (updates or {}).items():
            if v is None or str(v).strip() == "":
                settings.pop(k, None)
            else:
                settings[k] = str(v).strip()
        entry["settings"] = settings
        data[tag] = entry
        return save(data, path)


def effective_settings(tag, path=None):
    data = load(path)
    out = {k: str(v) for k, v in data.get("*", {}).items()}
    entry = data.get(tag) if isinstance(data.get(tag), dict) else {}
    out.update({k: str(v) for k, v in (entry.get("settings") or {}).items()})
    return out


def remove(tag, path=None):
    with _LOCK:
        data = load(path)
        data.pop(tag, None)
        return save(data, path)
