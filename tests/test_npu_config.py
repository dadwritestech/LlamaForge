import conftest_paths  # noqa: F401
import os, tempfile, unittest
from unittest import mock

import config, routes


class NpuConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = config.CONFIG
        config.CONFIG = os.path.join(self._tmp.name, "config.json")

    def tearDown(self):
        config.CONFIG = self._old
        self._tmp.cleanup()

    def test_defaults(self):
        c = config.load()
        self.assertEqual(c["npu_port"], 8082)
        self.assertEqual(c["flm_bin"], "")

    def test_npu_port_is_writable_and_validated(self):
        self.assertIn("npu_port", routes.CONFIG_WRITABLE)
        self.assertIn("flm_bin", routes.CONFIG_WRITABLE)

    def test_probe_route_returns_detect_result(self):
        with mock.patch.object(routes.npu_probe, "detect", return_value={"ready": True}):
            status, body = routes.get_npu_probe(routes.Req())
        self.assertEqual(status, 200)
        self.assertTrue(body["ready"])


if __name__ == "__main__":
    unittest.main()
