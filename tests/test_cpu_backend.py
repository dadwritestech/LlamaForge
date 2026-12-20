import conftest_paths  # noqa: F401
import os, tempfile, types, unittest
from unittest import mock

import backends, cpu_registry, routes
from test_backends import FakeDeps


class CpuDeps(FakeDeps):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.cpu = mock.Mock()
        self.cpu.status.return_value = []
        self.cpu.start.return_value = (True, "")

    def cpu_mgr(self):
        return self.cpu

    def cpu_schema(self):
        return {"groups": [], "count": 0}


class CpuBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        d = self._tmp.name
        self.gguf = os.path.join(d, "small.gguf")
        with open(self.gguf, "wb") as f:
            f.write(b"\0" * 1024)
        self.ini = os.path.join(d, "models.ini")
        with open(self.ini, "w", encoding="utf-8") as f:
            f.write(f"[small]\nmodel = {self.gguf}\n")
        self._p = mock.patch.object(cpu_registry, "DEFAULT_PATH",
                                    os.path.join(d, "cpu_models.json"))
        self._p.start()
        self.sbin = os.path.join(d, "llama-server.exe")
        open(self.sbin, "wb").close()
        self.deps = CpuDeps(config={"server_bin": self.sbin})
        self.b = backends.CpuBackend(self.deps)

    def tearDown(self):
        self._p.stop()
        self._tmp.cleanup()

    def _add(self):
        ok, err = cpu_registry.add_from_ini("small", ini=self.ini)
        self.assertTrue(ok, err)

    def test_available_follows_server_bin(self):
        self.assertTrue(self.b.available())
        self.assertFalse(backends.CpuBackend(CpuDeps()).available())

    def test_rows(self):
        self._add()
        r = self.b.list_models()[0]
        self.assertEqual((r["id"], r["backend"], r["status"]), ("cpu:small", "cpu", "offline"))
        self.assertEqual(r["eff_ctx"], "8192")
        self.assertEqual(r["modalities"], ["text"])
        self.assertNotIn("endpoint", r)

    def test_loaded_row_has_endpoint(self):
        self._add()
        self.deps.cpu.status.return_value = [{"model_id": "cpu:small", "state": "ready",
                                              "endpoint": "http://127.0.0.1:8083"}]
        r = self.b.list_models()[0]
        self.assertEqual((r["status"], r["endpoint"]), ("loaded", "http://127.0.0.1:8083"))

    def test_load_passes_the_registered_path_and_defaults(self):
        self._add()
        with mock.patch.object(backends.cpu_ctl.os, "cpu_count", return_value=16):
            self.assertEqual(self.b.load("cpu:small"), (True, ""))
        mid, path, flags = self.deps.cpu.start.call_args[0]
        self.assertEqual((mid, path), ("cpu:small", self.gguf))
        self.assertEqual(flags[flags.index("--cpu-range") + 1], "8-15")
        self.assertEqual(flags[flags.index("--threads") + 1], "4")

    def test_load_unknown(self):
        ok, err = self.b.load("cpu:ghost")
        self.assertFalse(ok)
        self.assertIn("unknown CPU model", err)
        self.deps.cpu.start.assert_not_called()

    def test_save_restarts_a_running_model(self):
        self._add()
        self.deps.cpu.status.return_value = [{"model_id": "cpu:small", "state": "ready"}]
        out = self.b.save("cpu:small", {"threads": "6"})
        self.assertTrue(out["restarted"])
        self.deps.cpu.stop.assert_called_once_with("cpu:small")
        flags = self.deps.cpu.start.call_args[0][2]
        self.assertEqual(flags[flags.index("--threads") + 1], "6")

    def test_delete_stops_and_forgets(self):
        self._add()
        self.assertEqual(self.b.delete("cpu:small"), (True, ""))
        self.deps.cpu.stop.assert_called_once_with("cpu:small")
        self.assertEqual(cpu_registry.models(), [])
        self.assertTrue(os.path.exists(self.gguf))      # the GGUF is never deleted


class CpuRouteTests(unittest.TestCase):
    def test_registry_knows_cpu(self):
        self.assertEqual(routes.REGISTRY.get("cpu").name, "cpu")

    def test_add_route_copies_from_ini(self):
        req = types.SimpleNamespace(body={"model": " small "})
        with mock.patch.object(routes.routes_cpu.cpu_registry, "add_from_ini",
                               return_value=(True, "")) as add:
            status, out = routes.post_cpu_add(req)
        add.assert_called_once_with("small")
        self.assertEqual((status, out), (200, {"ok": True, "id": "cpu:small"}))

    def test_add_route_refusal_is_400(self):
        req = types.SimpleNamespace(body={"model": "nope"})
        with mock.patch.object(routes.routes_cpu.cpu_registry, "add_from_ini",
                               return_value=(False, "nope is not in models.ini")):
            with self.assertRaises(routes.ApiError) as cm:
                routes.post_cpu_add(req)
        self.assertEqual(cm.exception.status, 400)

    def test_add_route_rejects_non_string(self):
        with self.assertRaises(routes.ApiError):
            routes.post_cpu_add(types.SimpleNamespace(body={"model": 5}))

    def test_schema_route(self):
        status, s = routes.get_cpu_schema(types.SimpleNamespace(body=None))
        self.assertEqual(status, 200)
        self.assertIn("threads", [k["key"] for g in s["groups"] for k in g["knobs"]])

    def test_cpu_port_is_a_validated_config_key(self):
        self.assertEqual(routes.CONFIG_WRITABLE["cpu_port"](8083), 8083)
        self.assertIsNone(routes.CONFIG_WRITABLE["cpu_port"](0))

    def test_clients_accept_the_cpu_hint(self):
        with mock.patch.object(routes.REGISTRY, "state", return_value={"models": [
                {"id": "cpu:small", "backend": "cpu", "status": "offline"}]}):
            row, backend = routes._resolve_model_row("cpu:small", "cpu")
        self.assertEqual((row["id"], backend), ("cpu:small", "cpu"))


if __name__ == "__main__":
    unittest.main()
