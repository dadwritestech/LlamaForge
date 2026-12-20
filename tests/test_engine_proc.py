import conftest_paths  # noqa: F401
import json, os, tempfile, unittest
from unittest import mock

import engine_proc


class FakeProc:
    pid = 5151
    rc = None

    def poll(self):
        return self.rc


class Dummy(engine_proc.ProcManager):
    NAME = "dummy"
    LABEL = "dummy-server"
    DEFAULT_IMAGE = "dummy"
    MISSING = "dummy-server not found"
    BUSY = "a dummy model is already running (stop it first)"

    def _argv(self, model_id, ref, flags):
        return [self.binary, "--model", ref, "--port", str(self.port), *flags]

    def _looks_right(self, image, expected):
        return os.path.basename(image).lower().startswith(expected)


class ProcManagerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.bin = os.path.join(self._tmp.name, "dummy.exe")
        open(self.bin, "wb").close()
        self.m = Dummy(self.bin, 9100, self._tmp.name, "dummy")

    def tearDown(self):
        self._tmp.cleanup()

    def test_record_and_log_are_named_after_the_engine(self):
        with mock.patch.object(engine_proc.slotproc, "_popen", return_value=FakeProc()) as p, \
             mock.patch.object(self.m, "_await_ready"):
            ok, err = self.m.start("d:x", "x.gguf", ["--a", "1"])
        self.assertTrue(ok, err)
        argv, log = p.call_args[0]
        self.assertEqual(argv, [self.bin, "--model", "x.gguf", "--port", "9100", "--a", "1"])
        self.assertEqual(log, os.path.join(self._tmp.name, "dummy.log"))
        with open(os.path.join(self._tmp.name, "dummy.json"), encoding="utf-8") as f:
            rec = json.load(f)
        self.assertEqual((rec["pid"], rec["port"], rec["model_id"], rec["image"]),
                         (5151, 9100, "d:x", "dummy"))

    def test_messages_come_from_the_subclass(self):
        m = Dummy("", 9100, self._tmp.name, "dummy")
        self.assertEqual(m.start("d:x", "x.gguf", []), (False, "dummy-server not found"))
        with mock.patch.object(engine_proc.slotproc, "_popen", return_value=FakeProc()), \
             mock.patch.object(self.m, "_await_ready"):
            self.m.start("d:x", "x.gguf", [])
            ok, err = self.m.start("d:y", "y.gguf", [])
        self.assertEqual((ok, err), (False, "a dummy model is already running (stop it first)"))

    def test_popen_failure_names_the_label(self):
        with mock.patch.object(engine_proc.slotproc, "_popen", side_effect=OSError("boom")):
            ok, err = self.m.start("d:x", "x.gguf", [])
        self.assertEqual((ok, err), (False, "could not start dummy-server: boom"))

    def test_health_url_uses_ready_path(self):
        seen = {}

        def fake(url, timeout=0):
            seen["url"] = url
            raise OSError("down")
        with mock.patch.object(engine_proc.urllib.request, "urlopen", fake):
            self.assertFalse(self.m._health_ok())
        self.assertEqual(seen["url"], "http://127.0.0.1:9100/health")

    def test_reconcile_defaults_a_missing_image_to_default_image(self):
        with open(os.path.join(self._tmp.name, "dummy.json"), "w", encoding="utf-8") as f:
            json.dump({"pid": 77, "port": 9100, "model_id": "d:x", "started_at": 1.0}, f)
        with mock.patch.object(engine_proc.procs, "table", return_value={77: (1, "dummy.exe")}), \
             mock.patch.object(self.m, "_health_ok", return_value=True):
            self.m.reconcile()
        self.assertEqual(self.m.status()[0]["state"], "ready")

    def test_base_class_hooks_are_abstract(self):
        base = engine_proc.ProcManager(self.bin, 1, self._tmp.name, "x")
        with self.assertRaises(NotImplementedError):
            base._argv("m", "r", [])
        with self.assertRaises(NotImplementedError):
            base._looks_right("x.exe", "x")


if __name__ == "__main__":
    unittest.main()
