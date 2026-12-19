import conftest_paths  # noqa: F401
import os, tempfile, unittest
from unittest import mock

import stats


class RecordUsageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        with mock.patch.object(stats, "STATS_FILE", os.path.join(self._tmp.name, "stats.json")):
            self.t = stats.StatsTracker()

    def tearDown(self):
        self._tmp.cleanup()

    def test_tokens_and_decode_speed(self):
        self.t.record_usage("npu:m:1b", 100, 50, 2.0)
        m = self.t.data["models"]["npu:m:1b"]
        self.assertEqual((m["prompt"], m["generated"]), (100, 50))
        self.assertEqual(m["dec_tokens"], 50)
        self.assertAlmostEqual(m["dec_secs"], 2.0)
        self.assertAlmostEqual(m["gen_secs"], 2.0)       # measured, not POLL_SECS

    def test_without_decode_speed_does_not_poison_tps(self):
        self.t.record_usage("npu:m:1b", 10, 5, 0.0)
        m = self.t.data["models"]["npu:m:1b"]
        self.assertEqual(m.get("dec_secs", 0), 0)
        self.assertEqual(m["generated"], 5)

    def test_existing_poll_accounting_unchanged(self):
        self.t._record_tokens("m", 1, 3)
        self.assertEqual(self.t.data["models"]["m"]["gen_secs"], stats.POLL_SECS)

    def test_daily_bucket_updated(self):
        self.t.record_usage("npu:m", 7, 9, 1.0)
        day = list(self.t.data["daily"].values())[-1]
        self.assertEqual((day["prompt"], day["generated"]), (7, 9))


if __name__ == "__main__":
    unittest.main()
