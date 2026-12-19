"""paths.py: code root vs data root (desktop builds keep data out of the install)."""
import conftest_paths  # noqa: F401
import os, sys, tempfile, unittest

import paths

ENV = "LLAMAFORGE_DATA_DIR"


class DataRootTest(unittest.TestCase):
    def setUp(self):
        self._old = os.environ.pop(ENV, None)
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        os.environ.pop(ENV, None)
        if self._old is not None:
            os.environ[ENV] = self._old

    def test_default_is_code_root(self):
        self.assertEqual(paths.data_root(), paths.CODE_ROOT)
        self.assertEqual(paths.data("config.json"), os.path.join(paths.CODE_ROOT, "config.json"))

    def test_env_overrides(self):
        os.environ[ENV] = self.tmp
        self.assertEqual(paths.data_root(), os.path.abspath(self.tmp))
        self.assertEqual(paths.data("logs"), os.path.join(os.path.abspath(self.tmp), "logs"))

    def test_blank_env_means_default(self):
        os.environ[ENV] = "   "
        self.assertEqual(paths.data_root(), paths.CODE_ROOT)

    def test_code_root_is_repo(self):
        self.assertTrue(os.path.isdir(os.path.join(paths.CODE_ROOT, "web")))
        self.assertTrue(os.path.isfile(os.path.join(paths.CODE_ROOT, "backend", "paths.py")))

    def test_set_from_argv(self):
        argv = ["server.py", "--desktop", "--data-dir", self.tmp, "--port", "0"]
        paths.set_from_argv(argv)
        self.assertEqual(os.environ[ENV], os.path.abspath(self.tmp))
        os.environ.pop(ENV)
        paths.set_from_argv(["server.py", f"--data-dir={self.tmp}"])
        self.assertEqual(os.environ[ENV], os.path.abspath(self.tmp))
        os.environ.pop(ENV)
        paths.set_from_argv(["server.py"])
        self.assertNotIn(ENV, os.environ)


class ModuleConstantsTest(unittest.TestCase):
    """With the env var set before import, every data file lands under it.
    Runs in a subprocess: reloading these modules in-process would swap out
    singletons (stats.TRACKER) other tests rely on."""

    PROBE = (
        "import json, sys; sys.path.insert(0, %r)\n"
        "import paths, config, stats, arena, proving, prices, reupload, vllm_registry\n"
        "print(json.dumps({'config': config.CONFIG, 'ini': config.DEFAULTS['models_ini'],"
        " 'abs': config._abs('models.ini'), 'root': config.ROOT, 'code': paths.CODE_ROOT,"
        " 'state': [stats.STATS_FILE, arena.ARENA_FILE, proving.PROVING_FILE, prices.CACHE,"
        " reupload.CACHE, vllm_registry.DEFAULT_PATH], 'bundled': prices.BUNDLED}))\n"
    )

    @classmethod
    def setUpClass(cls):
        import json, subprocess
        cls.tmp = os.path.abspath(tempfile.mkdtemp())
        env = dict(os.environ, **{ENV: cls.tmp})
        out = subprocess.run([sys.executable, "-c", cls.PROBE % conftest_paths.BACKEND],
                             env=env, capture_output=True, text=True, timeout=60)
        if out.returncode:
            raise AssertionError(out.stderr[-2000:])
        cls.got = json.loads(out.stdout.strip().splitlines()[-1])

    def under(self, p):
        return os.path.normcase(os.path.abspath(p)).startswith(os.path.normcase(self.tmp) + os.sep)

    def test_config_files(self):
        for k in ("config", "ini", "abs"):
            self.assertTrue(self.under(self.got[k]), self.got[k])
        self.assertEqual(self.got["root"], self.got["code"])   # ROOT stays the code root

    def test_state_files(self):
        for p in self.got["state"]:
            self.assertTrue(self.under(p), p)
        self.assertFalse(self.under(self.got["bundled"]))      # shipped file stays with the code

    def test_import_creates_nothing(self):
        self.assertEqual(os.listdir(self.tmp), [])


if __name__ == "__main__":
    unittest.main()
