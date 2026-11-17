import conftest_paths  # noqa: F401
import os, tempfile, unittest
from datetime import date, timedelta

import stats


class LedgerCase(unittest.TestCase):
    def setUp(self):
        self._orig = stats.STATS_FILE
        fd, self.path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        os.unlink(self.path)
        stats.STATS_FILE = self.path
        self.tr = stats.StatsTracker()

    def tearDown(self):
        stats.STATS_FILE = self._orig
        if os.path.exists(self.path):
            os.unlink(self.path)


def old_days(n):
    return {(date.today() - timedelta(days=i)).isoformat(): {"prompt": 1, "generated": 1}
            for i in range(1, n + 1)}


class RetentionTest(LedgerCase):
    def test_keeps_far_more_than_the_ui_shows(self):
        self.assertGreaterEqual(stats.DAILY_RETAIN, 1000)
        self.assertEqual(stats.DAILY_SHOW, 30)

    def test_forty_days_survive_a_new_record(self):
        with self.tr.lock:
            self.tr.data["daily"] = old_days(40)
            self.tr._record_tokens("m", 10, 5)
            self.assertEqual(len(self.tr.data["daily"]), 41)

    def test_trims_beyond_retention(self):
        with self.tr.lock:
            self.tr.data["daily"] = old_days(stats.DAILY_RETAIN + 5)
            self.tr._record_tokens("m", 10, 5)
            self.assertEqual(len(self.tr.data["daily"]), stats.DAILY_RETAIN)

    def test_summary_still_shows_only_the_last_thirty(self):
        with self.tr.lock:
            self.tr.data["daily"] = old_days(40)
        self.assertEqual(len(self.tr.summary()["daily"]), stats.DAILY_SHOW)


class LedgerTest(LedgerCase):
    def test_undated_is_totals_minus_dated_days(self):
        with self.tr.lock:
            m = self.tr._model("m")
            m["prompt"], m["generated"] = 500, 300
            self.tr.data["daily"] = {"2026-11-16": {"prompt": 100, "generated": 50, "wh": 2.5}}
        led = self.tr.ledger()
        self.assertEqual(led["undated"], {"prompt": 400, "generated": 250})
        self.assertEqual(led["totals"], {"prompt": 500, "generated": 300})
        self.assertEqual(led["days"], [{"date": "2026-11-16", "prompt": 100, "generated": 50, "wh": 2.5}])

    def test_undated_never_goes_negative(self):
        with self.tr.lock:
            m = self.tr._model("m")
            m["prompt"], m["generated"] = 10, 10
            self.tr.data["daily"] = {"2026-11-16": {"prompt": 100, "generated": 50}}
        self.assertEqual(self.tr.ledger()["undated"], {"prompt": 0, "generated": 0})

    def test_days_are_sorted_oldest_first(self):
        with self.tr.lock:
            self.tr.data["daily"] = {"2026-11-17": {"prompt": 1, "generated": 1},
                                     "2026-11-01": {"prompt": 1, "generated": 1}}
        self.assertEqual([d["date"] for d in self.tr.ledger()["days"]], ["2026-11-01", "2026-11-17"])


from unittest import mock


class EnergyTest(LedgerCase):
    def test_record_energy_adds_watt_hours_to_today(self):
        with self.tr.lock:
            self.tr._record_energy(300.0)
            self.tr._record_energy(300.0)
        wh = self.tr.data["daily"][date.today().isoformat()]["wh"]
        # first sample stands for POLL_SECS; the second, taken instantly, for ~0
        self.assertAlmostEqual(wh, 300.0 * stats.POLL_SECS / 3600.0, places=3)

    def test_energy_uses_the_measured_interval_capped(self):
        with self.tr.lock:
            self.tr._record_energy(360.0, now=100.0)     # first: POLL_SECS
            self.tr._record_energy(360.0, now=120.0)     # 20 s later
            self.tr._record_energy(360.0, now=5000.0)    # long gap: capped at 60 s
        wh = self.tr.data["daily"][date.today().isoformat()]["wh"]
        want = 360.0 * (stats.POLL_SECS + 20 + stats.ENERGY_MAX_GAP) / 3600.0
        self.assertAlmostEqual(wh, want, places=3)

    def test_zero_watts_is_a_no_op(self):
        with self.tr.lock:
            self.tr._record_energy(0.0)
        self.assertEqual(self.tr.data["daily"], {})

    def test_power_draw_sums_gpus_and_survives_noise(self):
        out = "300.25\n[N/A]\n 120.5 \n"
        with mock.patch.object(stats.osplat, "run_text", return_value=out) as rt:
            self.assertAlmostEqual(stats.power_draw_w(), 420.75)
        self.assertIn("power.draw", " ".join(rt.call_args[0][0]))

    def test_power_draw_is_zero_without_nvidia_smi(self):
        with mock.patch.object(stats.osplat, "run_text", return_value=""):
            self.assertEqual(stats.power_draw_w(), 0.0)

    def test_energy_survives_the_ledger_and_summary(self):
        with self.tr.lock:
            self.tr._record_tokens("m", 10, 5)
            self.tr._record_energy(360.0)
        today = date.today().isoformat()
        self.assertIn("wh", self.tr.ledger()["days"][-1])
        self.assertEqual(self.tr.summary()["daily"][-1]["date"], today)


if __name__ == "__main__":
    unittest.main()
