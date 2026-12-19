"""Build the desktop updater's latest.json from signed bundles.

Usage: python desktop/scripts/latest_json.py VERSION TAG DIR
Looks under DIR for each platform's updater bundle plus its .sig, and writes
latest.json in the current directory. Exits 1 if no signed bundle is found.
"""
import datetime
import json
import pathlib
import sys

REPO = "dadwritestech/LlamaForge"
KINDS = {
    "windows-x86_64": "-setup.exe",
    "linux-x86_64": ".AppImage",
    "darwin-aarch64": ".app.tar.gz",
}


def build(version, tag, root):
    platforms = {}
    for plat, suffix in KINDS.items():
        for f in sorted(pathlib.Path(root).rglob("*" + suffix)):
            sig = f.with_name(f.name + ".sig")
            if sig.is_file():
                platforms[plat] = {
                    "signature": sig.read_text(encoding="utf-8").strip(),
                    "url": f"https://github.com/{REPO}/releases/download/{tag}/{f.name}",
                }
                break
    return {
        "version": version,
        "notes": f"LlamaForge Desktop {version}",
        "pub_date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platforms": platforms,
    }


def main(argv):
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    out = build(argv[1], argv[2], argv[3])
    if not out["platforms"]:
        print("no signed bundles found; skipping latest.json", file=sys.stderr)
        return 1
    pathlib.Path("latest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("latest.json:", ", ".join(out["platforms"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
