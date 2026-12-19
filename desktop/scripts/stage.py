"""Stage the desktop bundle: a pinned standalone Python plus the app files.

    python desktop/scripts/stage.py [--target TRIPLE] [--skip-python]

Writes desktop/staged/python/ (python-build-standalone, SHA-256 verified) and
desktop/staged/app/ (backend/, web/, recipes/, templates/, docs/content/ and
the licence files: an allowlist, so no user data or dev files ever ship).
Run it before `cargo tauri build`. Stdlib only.
"""
import argparse, hashlib, json, os, platform, re, shutil, sys, tarfile, tempfile, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DESKTOP = os.path.dirname(HERE)
REPO = os.path.dirname(DESKTOP)
STAGED = os.path.join(DESKTOP, "staged")
CACHE = os.path.join(DESKTOP, ".cache")

# astral-sh/python-build-standalone, install_only_stripped. Digests are GitHub's
# own sha256 for each release asset. Bump all three together.
PBS_TAG = "20261215"
PBS_PY = "3.13.18"
PBS_SHA256 = {
    "x86_64-pc-windows-msvc":   "8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932",
    "x86_64-unknown-linux-gnu": "ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7",
    "aarch64-apple-darwin":     "d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8",
}
URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/"
       "{tag}/cpython-{py}+{tag}-{triple}-install_only_stripped.tar.gz")

APP_DIRS = ("backend", "web", "recipes", "templates", os.path.join("docs", "content"))
APP_FILES = ("LICENSE", "NOTICE", "LICENSE.llama.cpp.txt")
# Stdlib packages LlamaForge never imports; dropping them saves ~30 MB unpacked.
PRUNE_STDLIB = ("test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3")


def host_triple():
    m = platform.machine().lower()
    if sys.platform == "win32":
        return "x86_64-pc-windows-msvc"
    if sys.platform == "darwin":
        return "aarch64-apple-darwin"
    if sys.platform.startswith("linux") and m in ("x86_64", "amd64"):
        return "x86_64-unknown-linux-gnu"
    raise SystemExit(f"no pinned Python for {sys.platform}/{m}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(triple):
    """The verified archive for `triple`, downloaded once into desktop/.cache."""
    want = PBS_SHA256[triple]
    url = URL.format(tag=PBS_TAG, py=PBS_PY, triple=triple)
    os.makedirs(CACHE, exist_ok=True)
    dest = os.path.join(CACHE, url.rsplit("/", 1)[1])
    if os.path.isfile(dest) and sha256(dest) == want:
        return dest
    tmp = dest + ".part"
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    got = sha256(tmp)
    if got != want:
        os.remove(tmp)
        raise SystemExit(f"sha256 mismatch for {url}: got {got}, want {want}")
    os.replace(tmp, dest)
    return dest


def _safe_extract(archive, into):
    with tarfile.open(archive, "r:gz") as t:
        root = os.path.realpath(into)
        for m in t.getmembers():
            target = os.path.realpath(os.path.join(into, m.name))
            if target != root and not target.startswith(root + os.sep):
                raise SystemExit(f"archive member escapes: {m.name}")
            if m.issym() or m.islnk():
                link = os.path.realpath(os.path.join(os.path.dirname(target), m.linkname))
                if not link.startswith(root + os.sep):
                    raise SystemExit(f"archive link escapes: {m.name}")
        if sys.version_info >= (3, 12):
            t.extractall(into, filter="tar")
        else:
            t.extractall(into)


def stdlib_dir(py_root):
    win = os.path.join(py_root, "Lib")
    if os.path.isdir(win):
        return win
    lib = os.path.join(py_root, "lib")
    for n in sorted(os.listdir(lib)):
        if re.fullmatch(r"python3\.\d+", n):
            return os.path.join(lib, n)
    raise SystemExit(f"no stdlib under {py_root}")


def prune(py_root):
    std = stdlib_dir(py_root)
    for n in PRUNE_STDLIB:
        shutil.rmtree(os.path.join(std, n), ignore_errors=True)
    shutil.rmtree(os.path.join(py_root, "include"), ignore_errors=True)
    shutil.rmtree(os.path.join(py_root, "tcl"), ignore_errors=True)          # Windows Tcl/Tk
    shutil.rmtree(os.path.join(py_root, "share"), ignore_errors=True)        # man pages
    lib = os.path.join(py_root, "lib")
    if os.path.isdir(lib):
        for n in os.listdir(lib):
            if re.match(r"(tcl|tk|itcl|thread)\d", n):
                shutil.rmtree(os.path.join(lib, n), ignore_errors=True)
    for dirpath, dirnames, _ in os.walk(py_root):
        if "__pycache__" in dirnames:
            shutil.rmtree(os.path.join(dirpath, "__pycache__"), ignore_errors=True)
            dirnames.remove("__pycache__")


def stage_python(triple):
    archive = fetch(triple)
    out = os.path.join(STAGED, "python")
    shutil.rmtree(out, ignore_errors=True)
    tmp = tempfile.mkdtemp(prefix="lf-pbs-")
    try:
        _safe_extract(archive, tmp)
        shutil.move(os.path.join(tmp, "python"), out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    prune(out)
    return out


IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".pytest_cache")


def stage_app():
    out = os.path.join(STAGED, "app")
    shutil.rmtree(out, ignore_errors=True)
    for d in APP_DIRS:
        shutil.copytree(os.path.join(REPO, d), os.path.join(out, d), ignore=IGNORE)
    for f in APP_FILES:
        shutil.copy2(os.path.join(REPO, f), os.path.join(out, f))
    return out


def check_versions():
    """tauri.conf.json's version must match backend/version.py."""
    src = open(os.path.join(REPO, "backend", "version.py"), encoding="utf-8").read()
    want = re.search(r'VERSION\s*=\s*"([^"]+)"', src).group(1)
    conf = json.load(open(os.path.join(DESKTOP, "src-tauri", "tauri.conf.json"), encoding="utf-8"))
    if conf.get("version") != want:
        raise SystemExit(f"tauri.conf.json version {conf.get('version')!r} != backend {want!r}")
    return want


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", default=None, help="target triple (default: this machine)")
    ap.add_argument("--skip-python", action="store_true", help="only re-copy the app files")
    a = ap.parse_args(argv)
    ver = check_versions()
    triple = a.target or host_triple()
    if triple not in PBS_SHA256:
        raise SystemExit(f"unsupported target {triple}; known: {', '.join(PBS_SHA256)}")
    if not a.skip_python:
        print("python ->", stage_python(triple))
    print("app    ->", stage_app())
    print(f"staged LlamaForge {ver} for {triple}")


if __name__ == "__main__":
    main()
