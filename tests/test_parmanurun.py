"""parmanu runs one task with a model: finding anu, the argv, the exit-code outcome,
and a kill by PID tree. A fake `anu` (a Python script) stands in; nothing real runs."""
import conftest_paths  # noqa: F401
import os
import shutil
import sys
import tempfile
import textwrap
import threading
import time
import unittest

import parmanurun


class Argv(unittest.TestCase):
    def test_the_task_is_a_file_never_an_argument(self):
        a = parmanurun.argv(["anu"], "qwen-9b", "http://127.0.0.1:8080", "/t/task.txt", 30)
        self.assertEqual(a[:4], ["anu", "run", "--agent", "--headless"])
        self.assertEqual(a[a.index("--model") + 1], "qwen-9b")
        self.assertEqual(a[a.index("--base-url") + 1], "http://127.0.0.1:8080/v1")
        self.assertEqual(a[a.index("--wall-min") + 1], "30")
        self.assertEqual(a[-2:], ["--task-file", "/t/task.txt"])

    def test_v1_is_not_doubled(self):
        a = parmanurun.argv(["anu"], "m", "http://h:1/v1/", "t", 1)
        self.assertEqual(a[a.index("--base-url") + 1], "http://h:1/v1")


class Parse(unittest.TestCase):
    def test_summary_and_run_id(self):
        text, rid = parmanurun.parse_output("Fixed add().\nTests pass.\nRun: 2026-abc (see it with: anu ledger 2026-abc)\n")
        self.assertEqual((text, rid), ("Fixed add().\nTests pass.", "2026-abc"))

    def test_no_run_line(self):
        self.assertEqual(parmanurun.parse_output("just text"), ("just text", ""))
        self.assertEqual(parmanurun.parse_output(""), ("", ""))


class Locate(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_configured_file_wins_over_path(self):
        mine = os.path.join(self.d, "anu-mine")
        open(mine, "w").close()
        which = lambda n: "/usr/bin/anu"
        self.assertEqual(parmanurun.locate_how(mine, which=which, home=self.d),
                         ([mine], "parmanu_bin"))

    def test_a_bad_configured_path_does_not_fall_back(self):
        which = lambda n: "/usr/bin/anu"
        self.assertEqual(parmanurun.locate_how(os.path.join(self.d, "nope"), which=which,
                                               home=self.d), (None, ""))

    def test_path_then_install_script_then_nothing(self):
        if os.name == "nt":
            self.skipTest("a PATH hit on Windows goes through the npm shim lookup")
        self.assertEqual(parmanurun.locate_how("", which=lambda n: "/usr/bin/anu" if n == "anu" else None,
                                               home=self.d), (["/usr/bin/anu"], "path"))
        exe = os.path.join(self.d, ".local", "bin", "anu")
        os.makedirs(os.path.dirname(exe))
        open(exe, "w").close()
        self.assertEqual(parmanurun.locate_how("", which=lambda n: None, home=self.d),
                         ([exe], "install-script"))
        os.remove(exe)
        self.assertEqual(parmanurun.locate_how("", which=lambda n: None, home=self.d), (None, ""))

    def test_a_package_dir_runs_its_launcher_under_node(self):
        pkg = os.path.join(self.d, "parmanu")
        os.makedirs(os.path.join(pkg, "bin"))
        js = os.path.join(pkg, "bin", "anu.js")
        open(js, "w").close()
        cmd, src = parmanurun.locate_how(pkg, which=lambda n: "/usr/bin/node" if n == "node" else None)
        self.assertEqual((cmd, src), (["/usr/bin/node", js], "parmanu_bin"))


class Run(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.cfg = os.path.join(self.d, "config.json")
        with open(self.cfg, "w") as f:
            f.write('{"router_api_key": "SECRET-KEY-VALUE"}')
        self.fake = os.path.join(self.d, "fake_anu.py")
        self.cmd = [sys.executable, self.fake]

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def script(self, body):
        with open(self.fake, "w") as f:
            f.write(textwrap.dedent(body))

    def go(self, **kw):
        kw.setdefault("cmd", self.cmd)
        kw.setdefault("config_path", self.cfg)
        return parmanurun.run("do the thing", "m1", "http://127.0.0.1:8080", cwd=self.d, **kw)

    def test_verified_success(self):
        self.script("""
            import os, sys
            task = open(sys.argv[sys.argv.index('--task-file') + 1]).read()
            assert os.environ['ANU_LLAMAFORGE_CONFIG'] == %r
            print('did: ' + task)
            print('Run: r-1 (see it with: anu ledger r-1)')
        """ % self.cfg)
        r = self.go()
        self.assertTrue(r["ok"] and r["finished"], r)
        self.assertEqual((r["text"], r["run_id"], r["exit_code"]), ("did: do the thing", "r-1", 0))

    def test_exit_1_is_finished_but_unverified(self):
        self.script("import sys\nprint('partial answer')\nprint('Run: r-2')\nsys.exit(1)\n")
        r = self.go()
        self.assertFalse(r["ok"])
        self.assertTrue(r["finished"])
        self.assertIn("could not verify", r["error"])
        self.assertEqual(r["text"], "partial answer")

    def test_exit_2_is_an_infrastructure_error(self):
        self.script("import sys\nsys.stderr.write('connection refused\\n')\nsys.exit(2)\n")
        r = self.go()
        self.assertFalse(r["ok"] or r["finished"])
        self.assertIn("could not reach the model", r["error"])
        self.assertIn("connection refused", r["error"])

    def test_the_key_is_never_in_args_or_env(self):
        self.script("""
            import os, sys
            blob = ' '.join(sys.argv) + ' '.join(os.environ.values())
            print('LEAK' if 'SECRET-KEY-VALUE' in blob else 'clean')
        """)
        self.assertEqual(self.go()["text"], "clean")

    def test_the_task_file_is_removed_afterwards(self):
        self.script("""
            import sys
            print(sys.argv[sys.argv.index('--task-file') + 1])
        """)
        path = self.go()["text"]
        self.assertFalse(os.path.exists(path))

    def test_timeout_kills_its_own_tree(self):
        self.script("import time\ntime.sleep(60)\n")
        t0 = time.monotonic()
        r = self.go(timeout=1)
        self.assertTrue(r["timed_out"])
        self.assertIn("timeout", r["error"])
        self.assertLess(time.monotonic() - t0, 20)

    def test_cancel_kills_it(self):
        self.script("import time\ntime.sleep(60)\n")
        cancel = threading.Event()
        threading.Timer(0.5, cancel.set).start()
        r = self.go(cancel=cancel)
        self.assertTrue(r["cancelled"])
        self.assertEqual(r["error"], "cancelled")

    def test_progress_comes_from_stderr(self):
        self.script("import sys\nsys.stderr.write('phase: plan\\n')\nprint('ok')\n")
        seen = []
        self.go(progress=seen.append)
        self.assertIn("parmanu: phase: plan", seen)

    def test_missing_install_says_how(self):
        r = parmanurun.run("t", "m", "http://h", cwd=self.d, cmd=None,
                           parmanu_bin=os.path.join(self.d, "nope"))
        self.assertIn("npm i -g parmanu", r["error"])

    def test_bad_cwd(self):
        r = parmanurun.run("t", "m", "http://h", cwd=os.path.join(self.d, "nope"), cmd=self.cmd)
        self.assertIn("not a directory", r["error"])



class InGitRepo(unittest.TestCase):
    def test_finds_git_in_self_or_a_parent(self):
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "a", "b")
            os.makedirs(sub)
            self.assertFalse(parmanurun.in_git_repo(sub))
            os.mkdir(os.path.join(d, ".git"))
            self.assertTrue(parmanurun.in_git_repo(sub))
            self.assertTrue(parmanurun.in_git_repo(d))

    def test_git_file_counts_for_worktrees(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, ".git"), "w").write("gitdir: elsewhere\n")
            self.assertTrue(parmanurun.in_git_repo(d))

if __name__ == "__main__":
    unittest.main()
