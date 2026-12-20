import conftest_paths  # noqa: F401
import json, os, tempfile, unittest
from unittest import mock

import cpu_ctl


class DefaultsTests(unittest.TestCase):
    def test_sixteen_threads_box(self):
        self.assertEqual(cpu_ctl.default_settings(16),
                         {"threads": "4", "cpu-range": "8-15", "prio": "-1", "ctx-size": "8192"})

    def test_single_cpu_has_no_range(self):
        d = cpu_ctl.default_settings(1)
        self.assertEqual(d["threads"], "1")
        self.assertNotIn("cpu-range", d)

    def test_user_settings_override_defaults(self):
        eff = cpu_ctl.effective({"threads": "6", "prio": "0"}, n=16)
        self.assertEqual((eff["threads"], eff["prio"], eff["cpu-range"]), ("6", "0", "8-15"))

    def test_empty_user_value_keeps_default(self):
        self.assertEqual(cpu_ctl.effective({"threads": ""}, n=16)["threads"], "4")


class FlagTests(unittest.TestCase):
    def test_known_knobs_become_argv(self):
        flags = cpu_ctl.settings_to_flags({"threads": "4", "cpu-range": "8-15", "prio": "-1",
                                           "ctx-size": "8192", "cache-type-k": "q8_0"})
        self.assertEqual(flags, ["--threads", "4", "--cpu-range", "8-15", "--prio", "-1",
                                 "--ctx-size", "8192", "--cache-type-k", "q8_0"])

    def test_bad_values_and_unknown_keys_dropped(self):
        flags = cpu_ctl.settings_to_flags({
            "threads": "4; rm -rf /", "cpu-range": "15-8", "prio": "9",
            "cache-type-v": "f64", "port": "1", "model": "x.gguf", "ctx-size": "0x10"})
        self.assertEqual(flags, [])

    def test_range_bounds(self):
        self.assertEqual(cpu_ctl.settings_to_flags({"cpu-range": "0-0"}), ["--cpu-range", "0-0"])
        self.assertEqual(cpu_ctl.settings_to_flags({"cpu-range": "1000-1001"}), [])

    def test_schema_shape_matches_editor(self):
        s = cpu_ctl.schema(n=16)
        keys = [k["key"] for g in s["groups"] for k in g["knobs"]]
        self.assertEqual(sorted(keys), sorted(cpu_ctl.KNOBS))
        self.assertEqual(s["count"], len(cpu_ctl.KNOBS))
        knob = {k["key"]: k for g in s["groups"] for k in g["knobs"]}
        self.assertEqual(knob["threads"]["default"], "4")
        self.assertEqual(knob["prio"]["options"], ["-1", "0", "1", "2"])

    def test_argv_is_cpu_only_and_loopback(self):
        argv = cpu_ctl.build_argv("C:/ll/llama-server.exe", "D:/m/x.gguf", "cpu:x", 8083,
                                  ["--threads", "4"])
        self.assertEqual(argv, ["C:/ll/llama-server.exe", "-m", "D:/m/x.gguf",
                                "-dev", "none", "-ngl", "0", "--alias", "cpu:x",
                                "--host", "127.0.0.1", "--port", "8083", "--threads", "4"])

    def test_is_cpu(self):
        self.assertTrue(cpu_ctl.is_cpu("cpu:x"))
        self.assertFalse(cpu_ctl.is_cpu("x"))
        self.assertFalse(cpu_ctl.is_cpu(None))


class FakeProc:
    pid = 6262
    rc = None

    def poll(self):
        return self.rc


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.bin = os.path.join(self._tmp.name, "llama-server.exe")
        open(self.bin, "wb").close()
        self.m = cpu_ctl.Manager(self.bin, 8083, self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_start_records_cpu_json_with_llama_image(self):
        with mock.patch.object(cpu_ctl.slotproc, "_popen", return_value=FakeProc()) as p, \
             mock.patch.object(self.m, "_await_ready"):
            ok, err = self.m.start("cpu:x", "D:/m/x.gguf", ["--threads", "4"])
        self.assertTrue(ok, err)
        argv = p.call_args[0][0]
        self.assertEqual(argv[1:3], ["-m", "D:/m/x.gguf"])
        self.assertIn("none", argv)
        with open(os.path.join(self._tmp.name, "cpu.json"), encoding="utf-8") as f:
            rec = json.load(f)
        self.assertEqual((rec["pid"], rec["port"], rec["model_id"], rec["image"]),
                         (6262, 8083, "cpu:x", "llama-server"))

    def test_stop_only_kills_a_llama_image(self):
        with mock.patch.object(cpu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"):
            self.m.start("cpu:x", "D:/m/x.gguf", [])
        with mock.patch.object(cpu_ctl.procs, "table",
                               return_value={6262: (1, "C:/Windows/notepad.exe")}), \
             mock.patch.object(cpu_ctl.procs, "kill") as kill, \
             mock.patch.object(self.m, "_health_ok", return_value=False):
            self.m.stop("cpu:x")
        kill.assert_not_called()
        with mock.patch.object(cpu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"):
            self.m.start("cpu:x", "D:/m/x.gguf", [])
        with mock.patch.object(cpu_ctl.procs, "table",
                               return_value={6262: (1, "C:/ll/llama-server.exe")}), \
             mock.patch.object(cpu_ctl.procs, "kill") as kill, \
             mock.patch.object(self.m, "_health_ok", return_value=False):
            self.m.stop("cpu:x")
        kill.assert_called_once_with(6262)

    def test_missing_binary_message(self):
        ok, err = cpu_ctl.Manager("", 8083, self._tmp.name).start("cpu:x", "x.gguf", [])
        self.assertFalse(ok)
        self.assertIn("llama-server", err)

    def test_readiness_is_health(self):
        self.assertEqual(self.m.READY_PATH, "/health")


if __name__ == "__main__":
    unittest.main()
