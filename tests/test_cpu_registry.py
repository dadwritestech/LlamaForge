import conftest_paths  # noqa: F401
import importlib, os, tempfile, unittest
from unittest import mock

import cpu_registry, paths


class AddFromIniTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        d = self._tmp.name
        self.gguf = os.path.join(d, "small.gguf")
        open(self.gguf, "wb").close()
        self.ini = os.path.join(d, "models.ini")
        with open(self.ini, "w", encoding="utf-8") as f:
            f.write("[*]\nctx-size = 4096\n\n"
                    f"[small]\nmodel = {self.gguf}\n\n"
                    "[rel]\nmodel = small.gguf\n\n"
                    "[nopath]\nctx-size = 1\n\n"
                    f"[gone]\nmodel = {os.path.join(d, 'missing.gguf')}\n\n"
                    f"[notgguf]\nmodel = {self.ini}\n")
        self.reg = os.path.join(d, "cpu_models.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_copies_the_path_from_the_ini(self):
        self.assertEqual(cpu_registry.add_from_ini("small", ini=self.ini, path=self.reg), (True, ""))
        self.assertEqual(cpu_registry.models(self.reg), ["small"])
        self.assertEqual(cpu_registry.model_path("small", self.reg), self.gguf)

    def test_relative_path_resolves_next_to_the_ini(self):
        ok, err = cpu_registry.add_from_ini("rel", ini=self.ini, path=self.reg)
        self.assertTrue(ok, err)
        self.assertEqual(cpu_registry.model_path("rel", self.reg), self.gguf)

    def test_refusals(self):
        for mid, needle in (("nope", "not in models.ini"), ("nopath", "no model path"),
                            ("gone", "not found"), ("notgguf", "not found"),
                            ("*", "invalid"), ("../x", "invalid"), (None, "invalid")):
            ok, err = cpu_registry.add_from_ini(mid, ini=self.ini, path=self.reg)
            self.assertFalse(ok, mid)
            self.assertIn(needle, err, mid)
        self.assertEqual(cpu_registry.models(self.reg), [])

    def test_settings_and_remove(self):
        cpu_registry.add_from_ini("small", ini=self.ini, path=self.reg)
        cpu_registry.set_settings("small", {"threads": "6"}, self.reg)
        self.assertEqual(cpu_registry.effective_settings("small", self.reg), {"threads": "6"})
        cpu_registry.add_from_ini("small", ini=self.ini, path=self.reg)    # re-add keeps knobs
        self.assertEqual(cpu_registry.effective_settings("small", self.reg), {"threads": "6"})
        cpu_registry.remove("small", self.reg)
        self.assertEqual(cpu_registry.models(self.reg), [])


class DataRootTests(unittest.TestCase):
    def test_registry_lives_under_the_data_root(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {paths.ENV: d}):
                importlib.reload(cpu_registry)
                self.assertEqual(os.path.normcase(cpu_registry.DEFAULT_PATH),
                                 os.path.normcase(os.path.join(d, "cpu_models.json")))
        importlib.reload(cpu_registry)


if __name__ == "__main__":
    unittest.main()
