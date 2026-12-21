"""Detect an AMD XDNA2 NPU and the FastFlowLM (`flm`) CLI. Pure stdlib.

Everything that shells out goes through one injectable `run(argv, timeout)` so
the parsers and the decision logic are testable without the hardware."""
import json, os, re, shutil, subprocess, sys

import osplat

MIN_DRIVER = (32, 0, 203, 311)           # FLM v1.0.13 minimum on Windows
_NO_WINDOW = 0x08000000

# -cmatch, not -match: -match ignores case and "Input" contains "npu", so every
# "USB Input Device" matched. parse_pnp re-checks the name the same way.
_PNP_PS = ("Get-CimInstance Win32_PnPSignedDriver | "
           "Where-Object { $_.DeviceName -cmatch '\\bNPU\\b' } | "
           "Select-Object DeviceName,DriverVersion | ConvertTo-Json -Compress")
_NPU_NAME = re.compile(r"\bNPU\b")


def _run(argv, timeout=15):
    try:
        kw = {"creationflags": _NO_WINDOW} if osplat.IS_WIN else {}
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, **kw)
        return r.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_pnp(text):
    """PowerShell JSON -> {"device","driver"} or None."""
    try:
        data = json.loads(text) if text and text.strip() else None
    except ValueError:
        return None
    rows = data if isinstance(data, list) else [data]
    data = next((r for r in rows if isinstance(r, dict)
                 and _NPU_NAME.search(str(r.get("DeviceName") or ""))), None)
    if data is None:
        return None
    return {"device": str(data["DeviceName"]), "driver": str(data.get("DriverVersion") or "")}


def _ver(s):
    try:
        parts = tuple(int(p) for p in str(s).strip().split("."))
    except ValueError:
        return None
    return parts or None


def driver_ok(version, minimum=MIN_DRIVER):
    v = _ver(version)
    return bool(v) and v >= minimum


def parse_flm_version(text):
    m = re.search(r"(\d+\.\d+\.\d+)", text or "")
    return m.group(1) if m else ""


def find_flm(configured=""):
    if configured and os.path.isfile(configured):
        return configured
    return shutil.which("flm") or ""


def flm_argv(path):
    """argv prefix that runs `path`. A .py is the dev-only CPU stand-in
    (tools/fake_flm/fake_flm.py) and runs under this interpreter."""
    if str(path).lower().endswith(".py"):
        return [sys.executable, path]
    return [path]


def flm_image(path):
    """Process image name prefix to expect for a running `path` (see procs.is_flm)."""
    return "python" if str(path).lower().endswith(".py") else "flm"


def detect(cfg, run=_run):
    """One status dict for the Setup card. Never raises."""
    out = {"supported_os": bool(osplat.IS_WIN or osplat.IS_LINUX), "present": False,
           "device": "", "driver": "", "driver_ok": False,
           "driver_min": ".".join(map(str, MIN_DRIVER)),
           "flm_path": "", "flm_version": "", "simulated": False, "ready": False}
    if not out["supported_os"]:
        return out
    if osplat.IS_WIN:
        dev = parse_pnp(run(["powershell", "-NoProfile", "-Command", _PNP_PS]))
        if dev:
            out.update(present=True, device=dev["device"], driver=dev["driver"],
                       driver_ok=driver_ok(dev["driver"]))
    else:
        # Linux: amdxdna exposes /dev/accel/accel*; the kernel driver version
        # is not comparable to the Windows one, so presence is the check.
        present = os.path.exists("/dev/accel/accel0")
        out.update(present=present, device="/dev/accel/accel0" if present else "",
                   driver_ok=present)
    flm = find_flm((cfg or {}).get("flm_bin", ""))
    out["flm_path"] = flm
    if flm:
        raw = run(flm_argv(flm) + ["version"])
        out["flm_version"] = parse_flm_version(raw)
        out["simulated"] = "fake" in raw.lower()       # the dev-only CPU stand-in
    out["ready"] = bool(flm) and (out["simulated"] or (out["present"] and out["driver_ok"]))
    return out
