import conftest_paths  # noqa: F401
import json, os, tempfile, unittest

import procs


class NpuPlanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logdir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _record(self, pid, port=8082):
        with open(os.path.join(self.logdir, "npu.json"), "w", encoding="utf-8") as f:
            json.dump({"pid": pid, "port": port, "model_id": "npu:m:1b"}, f)

    def _plan(self, table, owner):
        return procs.plan({"router_port": 8080, "panel_port": 8090, "npu_port": 8082},
                          self.logdir, table, lambda port: owner.get(port))

    def test_flm_on_its_port_is_stopped(self):
        self._record(500)
        steps = self._plan({500: (1, "C:/flm/flm.exe")}, {8082: 500})
        self.assertIn(("NPU engine (FastFlowLM)", 500), steps)

    def test_recorded_pid_with_wrong_image_is_left_alone(self):
        self._record(500)
        steps = self._plan({500: (1, "C:/Windows/notepad.exe")}, {8082: 500})
        self.assertEqual([s for s in steps if s[1] == 500], [])

    def test_stale_record_with_port_taken_by_someone_else_is_left_alone(self):
        self._record(500)
        steps = self._plan({500: (1, "C:/flm/flm.exe"), 600: (1, "C:/x/other.exe")},
                           {8082: 600})
        self.assertEqual([s for s in steps if s[1] in (500, 600)], [])

    def test_python_stand_in_is_stopped_when_recorded_as_python(self):
        with open(os.path.join(self.logdir, "npu.json"), "w", encoding="utf-8") as f:
            json.dump({"pid": 500, "port": 8082, "model_id": "npu:m:1b", "image": "python"}, f)
        steps = self._plan({500: (1, "C:/Python314/python.exe")}, {8082: 500})
        self.assertIn(("NPU engine (FastFlowLM)", 500), steps)

    def test_python_is_not_stopped_without_the_python_record(self):
        self._record(500)                       # no "image" -> expects flm
        steps = self._plan({500: (1, "C:/Python314/python.exe")}, {8082: 500})
        self.assertEqual([s for s in steps if s[1] == 500], [])

    def test_no_record_no_step(self):
        self.assertEqual(self._plan({}, {}), [])

    def test_garbage_record_ignored(self):
        with open(os.path.join(self.logdir, "npu.json"), "w") as f:
            f.write("{nope")
        self.assertEqual(self._plan({}, {}), [])


class CpuPlanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logdir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def _record(self, pid, port=8083):
        with open(os.path.join(self.logdir, "cpu.json"), "w", encoding="utf-8") as f:
            json.dump({"pid": pid, "port": port, "model_id": "cpu:m",
                       "image": "llama-server"}, f)

    def _plan(self, table, owner):
        return procs.plan({"router_port": 8080, "panel_port": 8090, "cpu_port": 8083},
                          self.logdir, table, lambda port: owner.get(port))

    def test_llama_server_on_its_port_is_stopped(self):
        self._record(700)
        steps = self._plan({700: (1, "C:/ll/llama-server.exe")}, {8083: 700})
        self.assertIn(("CPU engine (llama-server)", 700), steps)

    def test_wrong_image_is_left_alone(self):
        self._record(700)
        steps = self._plan({700: (1, "C:/Windows/notepad.exe")}, {8083: 700})
        self.assertEqual([s for s in steps if s[1] == 700], [])

    def test_port_held_by_someone_else_is_left_alone(self):
        self._record(700)
        steps = self._plan({700: (1, "C:/ll/llama-server.exe"), 701: (1, "C:/x/o.exe")},
                           {8083: 701})
        self.assertEqual([s for s in steps if s[1] in (700, 701)], [])

    def test_engine_record_reads_any_engine(self):
        self._record(700)
        self.assertEqual(procs.engine_record(self.logdir, "cpu", "llama-server"),
                         (700, 8083, "llama-server"))
        self.assertIsNone(procs.engine_record(self.logdir, "nothing", "x"))


if __name__ == "__main__":
    unittest.main()
