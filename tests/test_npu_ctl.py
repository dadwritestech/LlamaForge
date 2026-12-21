import conftest_paths  # noqa: F401
import json, os, tempfile, time, unittest
from unittest import mock

import npu_ctl


class FlagTests(unittest.TestCase):
    def test_known_knobs_become_argv(self):
        flags = npu_ctl.settings_to_flags({"ctx-len": "8192", "pmode": "turbo",
                                           "prefix-cache-mb": "512"})
        self.assertEqual(flags, ["--ctx-len", "8192", "--pmode", "turbo",
                                 "--prefix-cache-mb", "512"])

    def test_unknown_and_managed_keys_dropped(self):
        flags = npu_ctl.settings_to_flags({"port": "1", "host": "0.0.0.0", "socket": "9",
                                           "quiet": "true", "--x": "1", "bogus": "1"})
        self.assertEqual(flags, [])

    def test_injection_shaped_values_rejected(self):
        for bad in ("1 --host 0.0.0.0", "1; calc", "$(x)", "-1", "1.5", "", " "):
            self.assertEqual(npu_ctl.settings_to_flags({"ctx-len": bad}), [], bad)
        self.assertEqual(npu_ctl.settings_to_flags({"pmode": "turbo --host x"}), [])
        self.assertEqual(npu_ctl.settings_to_flags({"pmode": "nonsense"}), [])

    def test_schema_shape_matches_editor(self):
        s = npu_ctl.schema()
        self.assertEqual(s["count"], sum(len(g["knobs"]) for g in s["groups"]))
        keys = {k["key"] for g in s["groups"] for k in g["knobs"]}
        self.assertEqual(keys, set(npu_ctl.KNOBS))
        for g in s["groups"]:
            for k in g["knobs"]:
                self.assertEqual(k["aliases"], [k["key"]])      # models.js curVal() needs aliases
                self.assertIn(k["type"], ("int", "choice"))

    def test_argv_is_a_list_bound_to_loopback(self):
        argv = npu_ctl.build_argv("C:/flm/flm.exe", "llama3.2:1b", 8082, ["--ctx-len", "4096"])
        self.assertEqual(argv[:3], ["C:/flm/flm.exe", "serve", "llama3.2:1b"])
        self.assertIn("127.0.0.1", argv)
        self.assertEqual(argv[argv.index("--port") + 1], "8082")
        self.assertEqual(argv[-2:], ["--ctx-len", "4096"])
        self.assertNotIn("0.0.0.0", argv)

    def test_argv_runs_a_py_stand_in_through_python(self):
        argv = npu_ctl.build_argv("D:/x/fake_flm.py", "m:1b", 8082, [])
        self.assertEqual(argv[1:4], ["D:/x/fake_flm.py", "serve", "m:1b"])
        self.assertTrue(argv[0].lower().endswith(("python.exe", "python", "python3")), argv[0])


class FakeProc:
    pid = 4242
    rc = None                  # set to an int to simulate the process exiting

    def poll(self):
        return self.rc


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        # start() checks os.path.isfile, so the flm binary must really exist.
        self.flm = os.path.join(self._tmp.name, "flm.exe")
        open(self.flm, "wb").close()
        self.m = npu_ctl.Manager(self.flm, 8082, self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_start_records_and_goes_starting(self):
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=FakeProc()) as p, \
             mock.patch.object(self.m, "_await_ready"):
            ok, err = self.m.start("npu:m:1b", "m:1b", ["--ctx-len", "4096"])
        self.assertTrue(ok, err)
        argv = p.call_args[0][0]
        self.assertEqual(argv[1:3], ["serve", "m:1b"])
        st = self.m.status()
        self.assertEqual(st[0]["state"], "starting")
        self.assertEqual(st[0]["model_id"], "npu:m:1b")
        with open(os.path.join(self._tmp.name, "npu.json"), encoding="utf-8") as f:
            rec = json.load(f)
        self.assertEqual((rec["pid"], rec["port"], rec["model_id"], rec["image"]),
                         (4242, 8082, "npu:m:1b", "flm"))

    def test_py_stand_in_is_checked_as_python(self):
        fake = os.path.join(self._tmp.name, "fake_flm.py")
        open(fake, "w").close()
        m = npu_ctl.Manager(fake, 8082, self._tmp.name)
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(m, "_await_ready"):
            m.start("npu:m:1b", "m:1b", [])
        with mock.patch.object(npu_ctl.procs, "table",
                               return_value={4242: (1, "C:/Python314/python.exe")}), \
             mock.patch.object(npu_ctl.procs, "kill") as kill, \
             mock.patch.object(m, "_health_ok", return_value=False):
            m.stop("npu:m:1b")
        kill.assert_called_once_with(4242)

    def test_second_start_refused(self):
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"):
            self.m.start("npu:a:1b", "a:1b", [])
            ok, err = self.m.start("npu:b:1b", "b:1b", [])
        self.assertFalse(ok)
        self.assertIn("already", err)

    def test_start_refuses_without_flm(self):
        m = npu_ctl.Manager("", 8082, self._tmp.name)
        ok, err = m.start("npu:a:1b", "a:1b", [])
        self.assertFalse(ok)
        self.assertIn("flm", err)

    def test_start_reports_popen_failure(self):
        with mock.patch.object(npu_ctl.slotproc, "_popen", side_effect=OSError("boom")):
            ok, err = self.m.start("npu:a:1b", "a:1b", [])
        self.assertFalse(ok)
        self.assertEqual(self.m.status(), [])

    def test_stop_kills_recorded_pid_only_and_clears_record(self):
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"):
            self.m.start("npu:m:1b", "m:1b", [])
        with mock.patch.object(npu_ctl.procs, "table",
                               return_value={4242: (1, "C:/flm/flm.exe")}), \
             mock.patch.object(npu_ctl.procs, "kill") as kill, \
             mock.patch.object(self.m, "_health_ok", return_value=False):
            self.assertTrue(self.m.stop("npu:m:1b"))
        kill.assert_called_once_with(4242)
        self.assertEqual(self.m.status(), [])
        self.assertFalse(os.path.exists(os.path.join(self._tmp.name, "npu.json")))

    def test_stop_never_kills_a_pid_with_the_wrong_image(self):
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"):
            self.m.start("npu:m:1b", "m:1b", [])
        with mock.patch.object(npu_ctl.procs, "table",
                               return_value={4242: (1, "C:/Windows/notepad.exe")}), \
             mock.patch.object(npu_ctl.procs, "kill") as kill, \
             mock.patch.object(self.m, "_health_ok", return_value=False):
            self.m.stop("npu:m:1b")
        kill.assert_not_called()

    def test_reconcile_adopts_live_flm(self):
        with open(os.path.join(self._tmp.name, "npu.json"), "w", encoding="utf-8") as f:
            json.dump({"pid": 77, "port": 8082, "model_id": "npu:m:1b", "started_at": 1.0}, f)
        with mock.patch.object(npu_ctl.procs, "table", return_value={77: (1, "flm.exe")}), \
             mock.patch.object(self.m, "_health_ok", return_value=True):
            self.m.reconcile()
        self.assertEqual(self.m.status()[0]["state"], "ready")

    def test_reconcile_drops_dead_record(self):
        p = os.path.join(self._tmp.name, "npu.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"pid": 77, "port": 8082, "model_id": "npu:m:1b", "started_at": 1.0}, f)
        with mock.patch.object(npu_ctl.procs, "table", return_value={}):
            self.m.reconcile()
        self.assertEqual(self.m.status(), [])
        self.assertFalse(os.path.exists(p))

    def test_dead_flm_goes_failed_and_frees_the_slot(self):
        proc = FakeProc()
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=proc), \
             mock.patch.object(self.m, "_await_ready"):
            self.m.start("npu:m:1b", "m:1b", [])
        self.m._set_state("npu:m:1b", "ready")
        proc.rc = 1                                   # crashed, or stop.ps1 killed it
        self.assertFalse(self.m.is_ready("npu:m:1b"))
        self.assertEqual(self.m.status()[0]["state"], "failed")
        self.assertFalse(os.path.exists(os.path.join(self._tmp.name, "npu.json")))
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"), \
             mock.patch.object(npu_ctl.procs, "table", return_value={}), \
             mock.patch.object(npu_ctl.procs, "kill") as kill:
            ok, err = self.m.start("npu:m:1b", "m:1b", [])
        self.assertTrue(ok, err)
        kill.assert_not_called()
        self.assertEqual(self.m.status()[0]["state"], "starting")

    def test_failed_but_alive_flm_is_stopped_before_a_restart(self):
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"):
            self.m.start("npu:m:1b", "m:1b", [])
        self.m._set_state("npu:m:1b", "failed")         # never got healthy in time
        with mock.patch.object(npu_ctl.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"), \
             mock.patch.object(npu_ctl.procs, "table",
                               return_value={4242: (1, "C:/flm/flm.exe")}), \
             mock.patch.object(npu_ctl.procs, "kill") as kill, \
             mock.patch.object(self.m, "_health_ok", return_value=False):
            ok, err = self.m.start("npu:m:1b", "m:1b", [])
        self.assertTrue(ok, err)
        kill.assert_called_once_with(4242)

    def test_is_ready(self):
        self.assertFalse(self.m.is_ready("npu:m:1b"))
        self.m.instance = {"model_id": "npu:m:1b", "port": 8082, "state": "ready",
                           "started_at": 0, "pid": 1}
        self.assertTrue(self.m.is_ready("npu:m:1b"))
        self.assertFalse(self.m.is_ready("npu:other:1b"))


if __name__ == "__main__":
    unittest.main()
