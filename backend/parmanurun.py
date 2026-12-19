"""Run parmanu once against a loaded model.

parmanu is a coding-agent harness for small local models
(https://github.com/dadwritestech/parmanu, MIT). LlamaForge drives it, it does
not ship it: install it with `npm i -g parmanu` (a prebuilt `anu` binary, no bun).

One run is `anu run --agent --headless` in cwd. Three things matter here:

- The router key never passes through LlamaForge's hands. The child gets
  ANU_LLAMAFORGE_CONFIG (the path of config.json), reads the key itself and
  redacts it. LlamaForge never opens the key, so it can't log or return it, and the task is never on the command line (a temp file).
- parmanu's outcome is its exit code: 0 done and verified, 1 finished without a
  verified result, 2 infrastructure (model unreachable). `anu run --json` prints
  ledger records, not a result, so the plain output is used: the summary, then
  a "Run: <id>" line.
- A timeout or cancel kills this run's own process tree by PID, never by name.
"""
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time

import config
import pirun
from pirun import IS_WIN, _NO_WINDOW

PACKAGE = "parmanu"
INSTALL_HINT = ("parmanu is not installed: run `npm i -g parmanu` "
                "(see https://github.com/dadwritestech/parmanu), "
                "or set parmanu_bin in config.json")
NOT_GIT_HINT = ("parmanu works only inside a git repository, and {cwd} is not in one: "
                "run `git init` there first, or pass a cwd inside a repo")
DEFAULT_TIMEOUT = 1800
MAX_TIMEOUT = 7200
MAX_TEXT = 50_000
_ERR_LINE = 300
_SHIM_EXTS = ("", ".cmd", ".bat", ".ps1")
_JS_EXTS = (".js", ".mjs", ".cjs")
_RUN_LINE = re.compile(r"^Run: (\S+)", re.M)


def in_git_repo(path):
    """True if path or a parent holds .git (a dir, or a file for worktrees)."""
    p = os.path.abspath(path)
    while True:
        if os.path.exists(os.path.join(p, ".git")):
            return True
        up = os.path.dirname(p)
        if up == p:
            return False
        p = up


def _entry(pkg_dir):
    """The launcher script inside an installed parmanu package, or None."""
    js = os.path.join(pkg_dir, "bin", "anu.js")
    return js if os.path.isfile(js) else None


def _with_node(js, which, near=None):
    node = pirun._node(which, near, IS_WIN) if js else None
    return [node, js] if node else None


def _from_shim(shim, which):
    # never execute an npm .cmd shim: cmd.exe re-parses its arguments
    d = os.path.dirname(shim)
    return _with_node(_entry(os.path.join(d, "node_modules", PACKAGE)), which, near=d)


def _configured(p, which):
    if os.path.isdir(p):
        return _with_node(_entry(p), which)
    if not os.path.isfile(p):
        return None
    ext = os.path.splitext(p)[1].lower()
    if ext in _JS_EXTS:
        return _with_node(p, which)
    if IS_WIN and ext in _SHIM_EXTS and ext:
        return _from_shim(p, which)
    return [p]


def locate_how(parmanu_bin="", which=shutil.which, home=None, isfile=os.path.isfile):
    """(command prefix, source) for anu: the configured parmanu_bin, then anu on
    PATH, then where the install script puts it. (None, "") when there is none."""
    p = (parmanu_bin or "").strip()
    if p:
        cmd = _configured(p, which)
        return cmd, "parmanu_bin" if cmd else ""
    for name in ("anu", "parmanu"):
        found = which(name)
        if not found:
            continue
        if IS_WIN and os.path.splitext(found)[1].lower() in _SHIM_EXTS:
            cmd = _from_shim(found, which)
            if cmd:
                return cmd, "path"
            continue
        return [found], "path"
    home = home or os.path.expanduser("~")
    exe = os.path.join(home, ".local", "bin", "anu.exe" if IS_WIN else "anu")
    if isfile(exe):
        return [exe], "install-script"
    return None, ""


def locate(parmanu_bin="", **kw):
    return locate_how(parmanu_bin, **kw)[0]


def argv(prefix, mid, endpoint, task_file, wall_min):
    base = (endpoint or "").rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return list(prefix) + ["run", "--agent", "--headless", "--model", mid,
                           "--base-url", base, "--wall-min", str(wall_min),
                           "--task-file", task_file]


def parse_output(stdout):
    """(answer text, run id) from anu run's plain output."""
    m = _RUN_LINE.search(stdout or "")
    text = (stdout[:m.start()] if m else (stdout or "")).strip()
    return text, (m.group(1) if m else "")


def run(task, model, endpoint, cwd=None, timeout=DEFAULT_TIMEOUT, cancel=None,
        progress=None, cmd=None, parmanu_bin="", config_path=None):
    """Run one task to the end. Never raises for run failures: see "ok"/"error"."""
    t0 = time.monotonic()
    cwd = cwd or os.getcwd()
    out = {"ok": False, "finished": False, "text": "", "error": "", "model": model,
           "endpoint": endpoint, "cwd": cwd, "run_id": "", "exit_code": None,
           "elapsed_s": 0.0, "timed_out": False, "cancelled": False}
    timeout = max(1, min(pirun._int(timeout) or DEFAULT_TIMEOUT, MAX_TIMEOUT))
    wall_min = max(1, timeout // 60)

    if not os.path.isdir(cwd):
        out["error"] = f"cwd is not a directory: {cwd}"
        return out
    cmd = cmd or locate(parmanu_bin)
    if not cmd:
        out["error"] = INSTALL_HINT
        return out

    cfg_path = config_path or config.CONFIG
    tmp = tempfile.mkdtemp(prefix="lf-anu-")
    try:
        task_file = os.path.join(tmp, "task.txt")
        with open(task_file, "w", encoding="utf-8") as f:
            f.write(task or "")
        env = dict(os.environ)
        env["ANU_LLAMAFORGE_CONFIG"] = cfg_path
        kw = ({"creationflags": _NO_WINDOW} if IS_WIN else {"start_new_session": True})
        try:
            proc = subprocess.Popen(argv(cmd, model, endpoint, task_file, wall_min),
                                    cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
        except OSError as e:
            out["error"] = f"could not start parmanu: {e}"
            return out

        chunks, err = [], []

        def read_out():
            for raw in proc.stdout:
                chunks.append(raw.decode("utf-8", "replace"))

        def read_err():
            for raw in proc.stderr:
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    err.append(line)
                    del err[:-50]
                    pirun._say(progress, "parmanu: " + line[:_ERR_LINE])

        threads = [threading.Thread(target=f, daemon=True) for f in (read_out, read_err)]
        for th in threads:
            th.start()
        while True:
            try:
                proc.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass
            if cancel is not None and cancel.is_set():
                out["cancelled"] = True
                pirun._kill_tree(proc)
                break
            if time.monotonic() - t0 > timeout:
                out["timed_out"] = True
                pirun._kill_tree(proc)
                break
        for th in threads:
            th.join(timeout=5)
        for pipe in (proc.stdout, proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass

        text, run_id = parse_output("".join(chunks))
        out.update(text=text, run_id=run_id, exit_code=proc.returncode)
        tail = "\n".join(err)[-1500:]
        rc = proc.returncode
        if out["cancelled"]:
            out["error"] = "cancelled"
        elif out["timed_out"]:
            out["error"] = f"parmanu hit the {timeout}s timeout"
        elif rc == 0:
            out["ok"] = out["finished"] = True
        elif rc == 1 and text:
            out["finished"] = True
            out["error"] = "parmanu finished but could not verify its work (exit 1)"
        elif rc == 2:
            out["error"] = "parmanu could not reach the model (exit 2)" + (f": {tail}" if tail else "")
        else:
            out["error"] = f"parmanu exited with code {rc}" + (f": {tail}" if tail else "")
        if len(out["text"]) > MAX_TEXT:
            out["text"] = out["text"][:MAX_TEXT] + "\n...[truncated]"
        return out
    finally:
        out["elapsed_s"] = round(time.monotonic() - t0, 1)
        shutil.rmtree(tmp, ignore_errors=True)
