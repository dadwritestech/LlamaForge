import conftest_paths  # noqa: F401
import os, unittest
from unittest import mock

import npu_probe

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "flm")


def _read(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return f.read()


class ParseTests(unittest.TestCase):
    def test_parse_pnp_object(self):
        d = npu_probe.parse_pnp(_read("pnp.json"))
        self.assertEqual(d["device"], "NPU Compute Accelerator Device")
        self.assertEqual(d["driver"], "32.0.203.329")

    def test_parse_pnp_list_takes_first(self):
        d = npu_probe.parse_pnp('[{"DeviceName":"A NPU","DriverVersion":"1.2.3.4"},{"DeviceName":"B","DriverVersion":"9"}]')
        self.assertEqual(d["device"], "A NPU")

    def test_parse_pnp_ignores_input_devices(self):
        # PowerShell -match is case-insensitive and "Input" contains "npu":
        # every keyboard/mouse used to be reported as the NPU.
        usb = '{"DeviceName":"USB Input Device","DriverVersion":"10.0.26100.1"}'
        self.assertIsNone(npu_probe.parse_pnp(usb))
        both = ('[{"DeviceName":"USB Input Device","DriverVersion":"10.0"},'
                '{"DeviceName":"NPU Compute Accelerator Device","DriverVersion":"32.0.203.329"}]')
        self.assertEqual(npu_probe.parse_pnp(both)["device"], "NPU Compute Accelerator Device")
        self.assertIn("-cmatch", npu_probe._PNP_PS)

    def test_parse_pnp_garbage_is_none(self):
        for bad in ("", "   ", "not json", "null", "[]", "42"):
            self.assertIsNone(npu_probe.parse_pnp(bad), bad)

    def test_driver_version_compare(self):
        self.assertTrue(npu_probe.driver_ok("32.0.203.329"))
        self.assertTrue(npu_probe.driver_ok("32.0.203.311"))
        self.assertTrue(npu_probe.driver_ok("32.1.0.0"))
        self.assertFalse(npu_probe.driver_ok("32.0.203.310"))
        self.assertFalse(npu_probe.driver_ok("31.9.999.999"))
        self.assertFalse(npu_probe.driver_ok(""))
        self.assertFalse(npu_probe.driver_ok("garbage"))

    def test_parse_flm_version(self):
        self.assertEqual(npu_probe.parse_flm_version("FLM v1.0.13\n"), "1.0.13")
        self.assertEqual(npu_probe.parse_flm_version("flm version 1.2.0 (build x)"), "1.2.0")
        self.assertEqual(npu_probe.parse_flm_version("nothing"), "")


class DetectTests(unittest.TestCase):
    def _detect(self, run_out, flm="C:/flm/flm.exe", win=True):
        calls = []

        def run(argv, timeout=15):
            calls.append(argv)
            return run_out(argv)

        with mock.patch.object(npu_probe.osplat, "IS_WIN", win), \
             mock.patch.object(npu_probe.osplat, "IS_LINUX", not win), \
             mock.patch.object(npu_probe, "find_flm", return_value=flm):
            return npu_probe.detect({}, run=run), calls

    def test_ready_when_device_driver_and_flm(self):
        def out(argv):
            return _read("pnp.json") if argv[0].lower().startswith("powershell") else "FLM v1.0.13"
        res, _ = self._detect(out)
        self.assertTrue(res["present"] and res["driver_ok"] and res["ready"])
        self.assertEqual(res["flm_version"], "1.0.13")

    def test_old_driver_not_ready(self):
        def out(argv):
            if argv[0].lower().startswith("powershell"):
                return '{"DeviceName":"NPU","DriverVersion":"32.0.203.100"}'
            return "FLM v1.0.13"
        res, _ = self._detect(out)
        self.assertTrue(res["present"])
        self.assertFalse(res["driver_ok"])
        self.assertFalse(res["ready"])

    def test_no_device(self):
        res, _ = self._detect(lambda argv: "")
        self.assertFalse(res["present"])
        self.assertFalse(res["ready"])

    def test_no_flm_binary_means_not_ready_and_no_flm_call(self):
        res, calls = self._detect(lambda a: _read("pnp.json"), flm="")
        self.assertTrue(res["present"])
        self.assertEqual(res["flm_path"], "")
        self.assertFalse(res["ready"])
        self.assertTrue(all(c[0].lower().startswith("powershell") for c in calls))

    def test_unsupported_os(self):
        with mock.patch.object(npu_probe.osplat, "IS_WIN", False), \
             mock.patch.object(npu_probe.osplat, "IS_LINUX", False):
            res = npu_probe.detect({}, run=lambda *a, **k: "")
        self.assertFalse(res["supported_os"])
        self.assertFalse(res["ready"])

    def test_fake_cpu_flm_is_ready_without_npu(self):
        def out(argv):
            if argv[0].lower().startswith("powershell"):
                return ""
            return "FLM v1.0.13-fake-cpu"
        res, calls = self._detect(out, flm="D:/x/fake_flm.py")
        self.assertFalse(res["present"])
        self.assertTrue(res["simulated"])
        self.assertTrue(res["ready"])
        self.assertEqual(calls[-1][1:], ["D:/x/fake_flm.py", "version"])

    def test_flm_argv_and_image(self):
        self.assertEqual(npu_probe.flm_argv("C:/flm/flm.exe"), ["C:/flm/flm.exe"])
        self.assertEqual(npu_probe.flm_argv("D:/x/fake_flm.py")[1:], ["D:/x/fake_flm.py"])
        self.assertEqual(npu_probe.flm_image("C:/flm/flm.exe"), "flm")
        self.assertEqual(npu_probe.flm_image("D:/x/FAKE_FLM.PY"), "python")


if __name__ == "__main__":
    unittest.main()
