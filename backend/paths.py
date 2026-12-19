"""Where LlamaForge's code lives, and where its data goes.

CODE_ROOT is the install folder (backend/, web/, recipes/, templates/). In a
desktop build it is read-only. The data root holds everything LlamaForge
writes: config.json, models.ini, logs/, engines/, models/, state *.json.

The data root defaults to CODE_ROOT, so a git checkout or script install keeps
working exactly as before. The desktop app passes --data-dir, which
server.py turns into LLAMAFORGE_DATA_DIR *before* importing anything else:
several modules compute their file paths at import time.
"""
import os

CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = "LLAMAFORGE_DATA_DIR"


def data_root():
    """The folder LlamaForge writes into (not created here)."""
    v = os.environ.get(ENV, "").strip()
    return os.path.abspath(os.path.expanduser(v)) if v else CODE_ROOT


def data(*parts):
    """A path under the data root."""
    return os.path.join(data_root(), *parts)


def set_from_argv(argv):
    """Export --data-dir PATH / --data-dir=PATH from argv as LLAMAFORGE_DATA_DIR.
    Leaves the environment alone when the flag is absent."""
    for i, a in enumerate(argv):
        v = None
        if a == "--data-dir" and i + 1 < len(argv):
            v = argv[i + 1]
        elif a.startswith("--data-dir="):
            v = a.split("=", 1)[1]
        if v and v.strip():
            os.environ[ENV] = os.path.abspath(os.path.expanduser(v.strip()))
            return
