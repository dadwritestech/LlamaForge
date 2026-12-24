"""stop.ps1 / stop.sh stop only what this LlamaForge copy started (review 05 #1).

They used to kill every llama-server on the machine and whatever held the
panel/router ports - a user's own llama-server, or XAMPP on 8080.
"""
import conftest_paths  # noqa: F401
import json, os, shutil, tempfile, unittest
from unittest import mock

import procs

CFG = {"router_port": 8080, "panel_port": 8090}
ROUTER, CHILD, GRANDCHILD, PANEL, STRANGER = 100, 101, 102, 200, 300


def table(**over):
    t = {
        ROUTER: (1, r"C:\lf\engines\b1\llama-server.exe"),
        CHILD: (ROUTER, r"C:\lf\engines\b1\llama-server.exe"),
        GRANDCHILD: (CHILD, r"C:\lf\engines\b1\llama-server.exe"),
        PANEL: (1, r"C:\lf\python\python.exe"),
        STRANGER: (1, r"C:\other\llama-server.exe"),
    }
    t.update(over)
    return t


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.logdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.logdir, True)

    def owners(self, router=ROUTER, panel=PANEL):
        return lambda port: {8080: router, 8090: panel}.get(port)

    def plan(self, procs_table=None, **owners):
        return procs.plan(CFG, self.logdir, procs_table or table(), self.owners(**owners))

    def test_recorded_router_its_children_and_the_panel(self):
        procs.write_pid(self.logdir, "router", ROUTER)
        procs.write_pid(self.logdir, "panel", PANEL)
        self.assertEqual(self.plan(), [("model instance", GRANDCHILD),
                                       ("model instance", CHILD),
                                       ("llama.cpp router", ROUTER),
                                       ("LlamaForge dashboard", PANEL)])

    def test_never_sweeps_an_unrelated_llama_server(self):
        procs.write_pid(self.logdir, "router", ROUTER)
        self.assertNotIn(STRANGER, [pid for _l, pid in self.plan()])

    def test_skips_a_port_owner_that_is_not_the_recorded_pid(self):
        """The router died and the user's own llama-server took the port."""
        procs.write_pid(self.logdir, "router", ROUTER)
        self.assertEqual(self.plan(router=STRANGER, panel=None), [])

    def test_skips_a_port_owner_that_is_not_a_llama_server(self):
        """XAMPP on 8080 - even when a reused PID matches the pidfile."""
        procs.write_pid(self.logdir, "router", ROUTER)
        t = table()
        t[ROUTER] = (1, r"C:\xampp\apache\bin\httpd.exe")
        self.assertEqual(self.plan(t, panel=None), [])

    def test_skips_a_panel_port_owner_that_is_not_python(self):
        t = table()
        t[PANEL] = (1, r"C:\Program Files\nodejs\node.exe")
        self.assertEqual(self.plan(t, router=None), [])

    def test_older_copy_without_pidfiles_still_stops_by_port_and_image(self):
        self.assertEqual([pid for _l, pid in self.plan()],
                         [GRANDCHILD, CHILD, ROUTER, PANEL])

    def test_garbage_pidfile_trusts_nothing(self):
        with open(procs.pidfile(self.logdir, "router"), "w") as f:
            f.write("not a pid")
        self.assertEqual(self.plan(panel=None), [])

    def test_nothing_on_the_ports(self):
        self.assertEqual(self.plan(router=None, panel=None), [])

    def test_never_stops_itself(self):
        with mock.patch.object(procs.os, "getpid", return_value=PANEL):
            self.assertEqual([pid for _l, pid in self.plan(router=None)], [])


SLOT, SLOT2 = 400, 401


class SlotProcsTest(unittest.TestCase):
    """Models pinned to their own build run in processes the panel started
    (slotproc.py), recorded in logs/slotprocs.json; stop takes those too."""
    def setUp(self):
        self.logdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.logdir, True)

    def records(self, recs):
        with open(os.path.join(self.logdir, "slotprocs.json"), "w", encoding="utf-8") as f:
            f.write(recs if isinstance(recs, str) else json.dumps(recs))

    def plan(self, t, ports):
        owners = {8080: None, 8090: None}
        owners.update(ports)
        return procs.plan(CFG, self.logdir, t, owners.get)

    def test_recorded_processes_holding_their_ports(self):
        self.records({"ik-model": {"pid": SLOT, "port": 8100, "bin": "/ik/llama-server"},
                      "other": {"pid": SLOT2, "port": 8101, "bin": "/b2/llama-server"}})
        t = table()
        t[SLOT] = (PANEL, r"C:\lf\engines\ik_llama\llama-server.exe")
        t[SLOT2] = (PANEL, r"C:\lf\engines\b2\llama-server.exe")
        self.assertEqual(sorted(self.plan(t, {8100: SLOT, 8101: SLOT2})),
                         [("model process", SLOT), ("model process", SLOT2)])

    def test_they_go_before_the_router_and_the_panel(self):
        procs.write_pid(self.logdir, "router", ROUTER)
        self.records({"m": {"pid": SLOT, "port": 8100}})
        t = table()
        t[SLOT] = (PANEL, "llama-server")
        steps = self.plan(t, {8080: ROUTER, 8090: PANEL, 8100: SLOT})
        self.assertEqual(steps[0], ("model process", SLOT))
        self.assertEqual(steps[-1], ("LlamaForge dashboard", PANEL))

    def test_a_reused_pid_is_left_alone(self):
        self.records({"m": {"pid": SLOT, "port": 8100}})
        t = table()
        t[SLOT] = (1, r"C:\Program Files\Steam\steam.exe")      # not a llama-server
        self.assertEqual(self.plan(t, {8100: SLOT}), [])
        t[SLOT] = (1, r"C:\other\llama-server.exe")             # the user's own, elsewhere
        self.assertEqual(self.plan(t, {8100: STRANGER, 9000: SLOT}), [])

    def test_still_starting_counts_when_the_panel_is_its_parent(self):
        """Before it binds its port, a process the panel started is still ours."""
        self.records({"m": {"pid": SLOT, "port": 8100}})
        t = table()
        t[SLOT] = (PANEL, "llama-server")
        self.assertEqual(self.plan(t, {8090: PANEL}),
                         [("model process", SLOT), ("LlamaForge dashboard", PANEL)])
        self.assertEqual(self.plan(t, {}), [])                  # parent unknown: not proven

    def test_gone_or_garbage_records(self):
        self.records({"m": {"pid": SLOT, "port": 8100}, "x": "junk", "y": {"pid": "no"}})
        self.assertEqual(self.plan(table(), {8100: SLOT}), [])  # not in the table
        self.records("not json")
        self.assertEqual(self.plan(table(), {}), [])
        self.records([1, 2])
        self.assertEqual(self.plan(table(), {}), [])

    def test_never_stops_itself(self):
        self.records({"m": {"pid": SLOT, "port": 8100}})
        t = table()
        t[SLOT] = (1, "llama-server")
        with mock.patch.object(procs.os, "getpid", return_value=SLOT):
            self.assertEqual(self.plan(t, {8100: SLOT}), [])


class ImageTest(unittest.TestCase):
    def test_names(self):
        self.assertTrue(procs.is_llama("/opt/lf/engines/b/llama-server"))
        self.assertTrue(procs.is_llama(r"C:\x\LLAMA-SERVER.EXE"))
        self.assertFalse(procs.is_llama("httpd"))
        self.assertTrue(procs.is_python("/Library/Frameworks/Python.framework/x/Python"))
        self.assertTrue(procs.is_python(r"C:\lf\python\pythonw.exe"))
        self.assertFalse(procs.is_python("node"))


class ParseTest(unittest.TestCase):
    def test_ps(self):
        text = "  100     1 /opt/lf/llama-server\n  101   100 llama-server\nbad line\n"
        self.assertEqual(procs.parse_ps(text), {100: (1, "/opt/lf/llama-server"),
                                                101: (100, "llama-server")})

    def test_cim(self):
        rows = [{"ProcessId": 4, "ParentProcessId": 0, "ExecutablePath": None, "Name": "System"},
                {"ProcessId": 100, "ParentProcessId": 4,
                 "ExecutablePath": r"C:\lf\llama-server.exe", "Name": "llama-server.exe"}]
        self.assertEqual(procs.parse_cim(json.dumps(rows)),
                         {4: (0, "System"), 100: (4, r"C:\lf\llama-server.exe")})
        self.assertEqual(procs.parse_cim(json.dumps(rows[1])), {100: (4, r"C:\lf\llama-server.exe")})
        self.assertEqual(procs.parse_cim("garbage"), {})


class VllmTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_not_set_up_means_wsl_is_left_alone(self):
        with mock.patch.object(procs, "IS_WIN", True):
            self.assertIsNone(procs.vllm_command({"vllm_port": 8081}, self.root))

    def test_only_the_server_on_our_port(self):
        open(os.path.join(self.root, "vllm_models.json"), "w").close()
        with mock.patch.object(procs, "IS_WIN", True):
            cmd = procs.vllm_command({"vllm_port": 8123, "wsl_distro": "Ubuntu"}, self.root)
        self.assertEqual(cmd[:3], ["wsl.exe", "-d", "Ubuntu"])
        self.assertIn("--port 8123( |$)", cmd[-1])


class StopTest(unittest.TestCase):
    def test_removes_the_pidfiles_of_what_it_stopped(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        logdir = os.path.join(root, "logs")
        procs.write_pid(logdir, "router", ROUTER)
        procs.write_pid(logdir, "panel", PANEL)
        with open(os.path.join(root, "config.json"), "w") as f:
            json.dump(CFG, f)
        killed = []
        with mock.patch.object(procs, "table", return_value=table()), \
             mock.patch.object(procs, "pid_on_port",
                               side_effect=lambda p: {8080: ROUTER, 8090: PANEL}[p]), \
             mock.patch.object(procs, "kill", side_effect=killed.append), \
             mock.patch("builtins.print"):
            procs.stop(root)
        self.assertEqual(killed, [GRANDCHILD, CHILD, ROUTER, PANEL])
        self.assertIsNone(procs.read_pid(logdir, "router"))
        self.assertIsNone(procs.read_pid(logdir, "panel"))

    def test_stops_model_processes_and_drops_their_records(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        logdir = os.path.join(root, "logs")
        os.makedirs(logdir)
        recs = os.path.join(logdir, "slotprocs.json")
        with open(recs, "w") as f:
            json.dump({"m": {"pid": 400, "port": 8100}}, f)
        t = table()
        t[400] = (PANEL, "llama-server")
        killed = []
        with mock.patch.object(procs, "table", return_value=t), \
             mock.patch.object(procs, "pid_on_port",
                               side_effect=lambda p: {8100: 400}.get(p)), \
             mock.patch.object(procs, "kill", side_effect=killed.append), \
             mock.patch("builtins.print"):
            procs.stop(root)
        self.assertEqual(killed, [400])
        self.assertFalse(os.path.exists(recs))


class ScriptsTest(unittest.TestCase):
    """The shell side stays thin: no machine-wide sweeps."""
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def read(self, name):
        with open(os.path.join(self.ROOT, name), encoding="utf-8-sig") as f:
            return f.read()

    def test_stop_scripts_delegate_and_never_sweep(self):
        for name in ("stop.ps1", "stop.sh"):
            text = self.read(name)
            self.assertIn("procs.py", text, name)
            self.assertNotIn("Get-Process llama-server", text, name)
            self.assertNotIn("pkill", text, name)

    def test_launchers_record_the_router_pid(self):
        self.assertIn("router.pid", self.read("run.ps1"))
        self.assertIn("router.pid", self.read("run.sh"))

    def test_windows_launch_failures_are_visible(self):
        """'I click the icon and nothing happens' (review 05 #4)."""
        run = self.read("run.ps1")
        self.assertIn("launcher.log", run)
        self.assertIn("panel.err.log", run)
        self.assertIn('-notmatch "^python"', run)      # a foreign app on the panel port
        vbs = self.read("LlamaForge.vbs")
        self.assertIn(", 0, True)", vbs)               # waits for run.ps1's exit code
        self.assertIn("MsgBox", vbs)

    def test_installers_never_fall_back_to_master(self):
        """A branch install records no version and never gets an update (05 #2)."""
        for name in ("install.ps1", "install.sh"):
            text = self.read(name)
            self.assertIn("/releases/latest", text, name)
            self.assertIn("/releases?per_page=", text, name)
            self.assertNotIn('"master"', text, name)
            self.assertIn("LLAMAFORGE_REF", text, name)

    def test_launchers_no_longer_pin_context(self):
        for name in ("run.ps1", "run.sh"):
            self.assertNotIn("ctx-size", self.read(name), name)


if __name__ == "__main__":
    unittest.main()
