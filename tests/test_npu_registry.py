import conftest_paths  # noqa: F401
import json, os, tempfile, unittest

import npu_registry as reg


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.p = os.path.join(self._tmp.name, "npu_models.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_missing_file_is_empty(self):
        self.assertEqual(reg.models(self.p), [])
        self.assertEqual(reg.load(self.p), {"*": {}})

    def test_corrupt_file_is_empty(self):
        with open(self.p, "w") as f:
            f.write("{nope")
        self.assertEqual(reg.models(self.p), [])

    def test_valid_tag(self):
        for ok in ("llama3.2:1b", "qwen3:4b", "org/name:tag", "a"):
            self.assertTrue(reg.valid_tag(ok), ok)
        for bad in ("", " ", "-x", "a b", "a;b", "a&b", "a" * 80, "../x", "a\nb", 5, None):
            self.assertFalse(reg.valid_tag(bad), bad)

    def test_upsert_and_settings(self):
        reg.upsert("llama3.2:1b", {"size_bytes": 123}, self.p)
        reg.set_settings("llama3.2:1b", {"ctx-len": "8192", "pmode": "turbo"}, self.p)
        self.assertEqual(reg.models(self.p), ["llama3.2:1b"])
        self.assertEqual(reg.effective_settings("llama3.2:1b", self.p),
                         {"ctx-len": "8192", "pmode": "turbo"})

    def test_globals_merge_under_model_settings(self):
        reg.save({"*": {"pmode": "balanced", "ctx-len": "4096"},
                  "m:1b": {"settings": {"ctx-len": "8192"}}}, self.p)
        self.assertEqual(reg.effective_settings("m:1b", self.p),
                         {"pmode": "balanced", "ctx-len": "8192"})

    def test_empty_value_removes_knob(self):
        reg.upsert("m:1b", {}, self.p)
        reg.set_settings("m:1b", {"ctx-len": "8192"}, self.p)
        reg.set_settings("m:1b", {"ctx-len": ""}, self.p)
        self.assertEqual(reg.effective_settings("m:1b", self.p), {})

    def test_remove(self):
        reg.upsert("m:1b", {}, self.p)
        reg.remove("m:1b", self.p)
        self.assertEqual(reg.models(self.p), [])

    def test_atomic_file_is_valid_json(self):
        reg.upsert("m:1b", {"size_bytes": 1}, self.p)
        with open(self.p, encoding="utf-8") as f:
            self.assertIn("m:1b", json.load(f))


class DataRootTests(unittest.TestCase):
    def test_registry_lives_under_the_data_root(self):
        import importlib, paths
        from unittest import mock
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {paths.ENV: d}):
            fresh = importlib.reload(reg)
            self.assertEqual(fresh.DEFAULT_PATH,
                             os.path.join(os.path.abspath(d), "npu_models.json"))
        importlib.reload(reg)


if __name__ == "__main__":
    unittest.main()
