import conftest_paths  # noqa: F401
import os, tempfile, unittest
from unittest import mock

import backends, npu_registry
from test_backends import FakeDeps


class NpuDeps(FakeDeps):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.npu = mock.Mock()
        self.npu.status.return_value = []

    def npu_mgr(self):
        return self.npu

    def npu_schema(self):
        return {"groups": [], "count": 0}


class NpuBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._path = os.path.join(self._tmp.name, "npu_models.json")
        self._p = mock.patch.object(npu_registry, "DEFAULT_PATH", self._path)
        self._p.start()
        self.deps = NpuDeps()
        self.b = backends.NpuBackend(self.deps)

    def tearDown(self):
        self._p.stop()
        self._tmp.cleanup()

    def test_unavailable_without_flm(self):
        with mock.patch.object(backends.npu_probe, "find_flm", return_value=""):
            self.assertFalse(self.b.available())

    def test_available_with_flm_on_supported_os(self):
        with mock.patch.object(backends.npu_probe, "find_flm", return_value="C:/flm.exe"), \
             mock.patch.object(backends.osplat, "IS_WIN", True):
            self.assertTrue(self.b.available())

    def test_rows_are_prefixed_and_offline_by_default(self):
        npu_registry.upsert("llama3.2:1b", {"size_bytes": 2 * 1024**3})
        rows = self.b.list_models()
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual((r["id"], r["backend"], r["status"]), ("npu:llama3.2:1b", "npu", "offline"))
        self.assertEqual(r["file_gib"], 2.0)
        self.assertNotIn("endpoint", r)

    def test_loaded_row_has_endpoint_and_ctx(self):
        npu_registry.upsert("m:1b", {})
        npu_registry.set_settings("m:1b", {"ctx-len": "8192"})
        self.deps.npu.status.return_value = [{"model_id": "npu:m:1b", "state": "ready",
                                              "endpoint": "http://127.0.0.1:8082"}]
        r = self.b.list_models()[0]
        self.assertEqual(r["status"], "loaded")
        self.assertEqual(r["eff_ctx"], "8192")
        self.assertEqual(r["endpoint"], "http://127.0.0.1:8082")

    def test_failed_flag(self):
        npu_registry.upsert("m:1b", {})
        self.deps.npu.status.return_value = [{"model_id": "npu:m:1b", "state": "failed",
                                              "endpoint": "x"}]
        r = self.b.list_models()[0]
        self.assertTrue(r["failed"])
        self.assertEqual(r["status"], "offline")

    def test_load_passes_tag_and_flags(self):
        npu_registry.upsert("m:1b", {})
        npu_registry.set_settings("m:1b", {"ctx-len": "4096", "bogus": "1"})
        self.deps.npu.start.return_value = (True, "")
        ok, err = self.b.load("npu:m:1b")
        self.assertTrue(ok)
        self.deps.npu.start.assert_called_once_with("npu:m:1b", "m:1b", ["--ctx-len", "4096"])

    def test_load_unknown_model(self):
        ok, err = self.b.load("npu:nope:1b")
        self.assertFalse(ok)
        self.assertIn("unknown", err)

    def test_unload_and_save_restart(self):
        npu_registry.upsert("m:1b", {})
        self.deps.npu.status.return_value = [{"model_id": "npu:m:1b", "state": "ready"}]
        self.deps.npu.start.return_value = (True, "")
        res = self.b.save("npu:m:1b", {"ctx-len": "2048"})
        self.assertTrue(res["restarted"])
        self.deps.npu.stop.assert_called_once_with("npu:m:1b")
        self.deps.npu.start.assert_called_once()
        self.assertTrue(self.b.unload("npu:m:1b")[0])

    def test_delete_removes_from_registry(self):
        npu_registry.upsert("m:1b", {})
        self.assertEqual(self.b.delete("npu:m:1b"), (True, ""))
        self.assertEqual(npu_registry.models(), [])

    def test_registry_routes_npu_hint(self):
        reg = backends.Registry(self.deps)
        with mock.patch.object(backends.npu_probe, "find_flm", return_value="C:/flm.exe"), \
             mock.patch.object(backends.osplat, "IS_WIN", True):
            self.assertEqual(reg.for_model("npu:m:1b", "npu").name, "npu")

    def test_registry_state_includes_npu_rows(self):
        npu_registry.upsert("m:1b", {})
        reg = backends.Registry(self.deps)
        with mock.patch.object(backends.npu_probe, "find_flm", return_value="C:/flm.exe"), \
             mock.patch.object(backends.osplat, "IS_WIN", True):
            ids = [m["id"] for m in reg.state()["models"]]
        self.assertIn("npu:m:1b", ids)


class ResolveTests(unittest.TestCase):
    def test_npu_hint_not_rejected(self):
        import routes
        row = {"id": "npu:m:1b", "backend": "npu"}
        with mock.patch.object(routes.REGISTRY, "state", return_value={"models": [row]}):
            self.assertEqual(routes._resolve_model_row("npu:m:1b", "npu"), (row, "npu"))


if __name__ == "__main__":
    unittest.main()
