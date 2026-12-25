"""Which release the one-line installers pick (issue #57).

The repo also publishes desktop-v* releases. When one was GitHub's "Latest",
the installers took its tag for a branch name and every install died on a 404.
"""
import conftest_paths  # noqa: F401
import json, os, re, shutil, subprocess, tempfile, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASES = [
    {"tag_name": "desktop-v0.22.0", "draft": False, "prerelease": False},
    {"tag_name": "v0.23.0", "draft": False, "prerelease": True},
    {"tag_name": "v0.9.0", "draft": False, "prerelease": False},
    {"tag_name": "v0.21.0", "draft": False, "prerelease": False},
    {"tag_name": "v0.20.0", "draft": False, "prerelease": False},
]
# Answers the redirect probe and the API; logs, then refuses, the archive.
FAKE_CURL = """#!/bin/sh
for a in "$@"; do case "$a" in https://*) url="$a" ;; esac; done
printf '%s\\n' "$url" >> "$FAKE_DIR/urls"
case "$url" in
  https://github.com/*/releases/latest)
    [ -n "$FAKE_LATEST" ] || exit 22
    printf 'https://github.com/dadwritestech/LlamaForge/releases/tag/%s' "$FAKE_LATEST" ;;
  https://api.github.com/*/releases[?]*)
    while [ "$1" != "-o" ]; do shift; done
    cp "$FAKE_DIR/releases.json" "$2" ;;
  *) exit 22 ;;
esac
"""


# Git for Windows' sh.exe puts its own curl ahead of the fake one.
@unittest.skipIf(os.name == "nt", "install.sh is for Linux and macOS")
class InstallSh(unittest.TestCase):
    def archive_url(self, latest):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        curl = os.path.join(d, "curl")
        with open(curl, "w", newline="\n") as f:
            f.write(FAKE_CURL)
        os.chmod(curl, 0o755)
        with open(os.path.join(d, "releases.json"), "w") as f:
            json.dump(RELEASES, f)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMAFORGE_")}
        env.update(FAKE_DIR=d.replace("\\", "/"), FAKE_LATEST=latest,
                   LLAMAFORGE_HOME=os.path.join(d, "home").replace("\\", "/"),
                   LLAMAFORGE_NO_LAUNCH="1", LLAMAFORGE_NO_SHORTCUTS="1",
                   PATH=d + os.pathsep + env["PATH"])
        subprocess.run([shutil.which("sh"), os.path.join(ROOT, "install.sh")],
                       env=env, capture_output=True, timeout=60)
        with open(os.path.join(d, "urls")) as f:
            return f.read().split()[-1]

    def test_an_app_release_is_used_as_is(self):
        self.assertTrue(self.archive_url("v0.21.0").endswith("/archive/refs/tags/v0.21.0.tar.gz"))

    def test_a_desktop_release_marked_latest_is_skipped(self):
        self.assertTrue(self.archive_url("desktop-v0.22.0").endswith("/archive/refs/tags/v0.21.0.tar.gz"))

    def test_a_failed_redirect_probe_still_reaches_the_api(self):
        self.assertTrue(self.archive_url("").endswith("/archive/refs/tags/v0.21.0.tar.gz"))


@unittest.skipUnless(shutil.which("powershell") or shutil.which("pwsh"), "needs PowerShell")
class InstallPs1(unittest.TestCase):
    """Runs the script's own Select-AppTag on canned API data."""
    def select(self, releases):
        with open(os.path.join(ROOT, "install.ps1"), encoding="utf-8-sig") as f:
            m = re.search(r"^  function Select-AppTag.*?^  }", f.read(), re.S | re.M)
        self.assertIsNotNone(m, "install.ps1 has no Select-AppTag")
        script = m.group(0) + "\n$r = $env:LF_RELEASES | ConvertFrom-Json\nSelect-AppTag $r"
        exe = shutil.which("powershell") or shutil.which("pwsh")
        p = subprocess.run([exe, "-NoProfile", "-Command", script], capture_output=True, text=True,
                           env={**os.environ, "LF_RELEASES": json.dumps(releases)}, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.strip()

    def test_newest_app_release_wins(self):
        self.assertEqual(self.select(RELEASES), "v0.21.0")

    def test_no_app_release_gives_nothing(self):
        self.assertEqual(self.select(RELEASES[:1]), "")


class RedirectProbe(unittest.TestCase):
    def test_ps1_redirect_accepts_only_app_tags(self):
        with open(os.path.join(ROOT, "install.ps1"), encoding="utf-8-sig") as f:
            pat = re.search(r"-match '(/releases/tag/[^']+)'", f.read()).group(1)
        base = "https://github.com/dadwritestech/LlamaForge/releases/tag/"
        self.assertEqual(re.search(pat, base + "v0.21.0").group(1), "v0.21.0")
        self.assertIsNone(re.search(pat, base + "desktop-v0.21.0"))


if __name__ == "__main__":
    unittest.main()
