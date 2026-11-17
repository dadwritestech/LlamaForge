import conftest_paths  # noqa: F401
import unittest
from datetime import date

import payback

MODEL = {"vendor": "acme", "id": "acme-big", "label": "Acme Big", "tier": "flagship",
         "history": [{"from": "2026-01-01", "in_per_m": 10.0, "out_per_m": 50.0}]}
TODAY = date(2026, 11, 17)


def day(d, **kw):
    return {"date": d, "prompt": 1_000_000, "generated": 1_000_000, **kw}   # = $60 saved


def ledger(days, undated=(0, 0)):
    return {"days": days, "undated": {"prompt": undated[0], "generated": undated[1]},
            "totals": {"prompt": 0, "generated": 0}, "first_seen": 0}


class CleanTest(unittest.TestCase):
    def test_accepts_a_full_dict(self):
        out = payback.clean({"paid": {"RTX 5080": 1000, "RTX 5060 Ti": "450.5", }, "since": "2026-09-01",
                             "kwh_usd": 0.15})
        self.assertIsNone(out)                                   # a string price is refused
        out = payback.clean({"paid": {"RTX 5080": 1000, "RTX 5060 Ti": 450.5}, "since": "2026-09-01",
                             "kwh_usd": 0.15})
        self.assertEqual(out, {"paid": {"RTX 5080": 1000.0, "RTX 5060 Ti": 450.5},
                               "since": "2026-09-01", "kwh_usd": 0.15})

    def test_blank_values_are_dropped_and_empty_dict_clears(self):
        self.assertEqual(payback.clean({}), {})
        out = payback.clean({"paid": {"A": "", "B": None, "C": 0}, "since": "", "kwh_usd": ""})
        self.assertEqual(out, {"paid": {}, "since": "", "kwh_usd": 0.0})

    def test_rejects_bad_values(self):
        for bad in ({"paid": {"A": -1}}, {"paid": {"A": float("nan")}}, {"paid": {"A": True}},
                    {"paid": {"A": 10 ** 9}}, {"paid": []}, {"paid": {"": 5}},
                    {"since": "last week"}, {"kwh_usd": -0.1}, {"kwh_usd": 99},
                    {"kwh_usd": "cheap"}, "nope", None):
            self.assertIsNone(payback.clean(bad), repr(bad))

    def test_too_many_gpus(self):
        self.assertIsNone(payback.clean({"paid": {f"g{i}": 1 for i in range(17)}}))


class BuildTest(unittest.TestCase):
    def test_nothing_paid_means_no_meter(self):
        self.assertIsNone(payback.build({}, MODEL, ledger([]), TODAY))
        self.assertIsNone(payback.build({"paid": {}}, MODEL, ledger([]), TODAY))
        self.assertIsNone(payback.build({"paid": {"A": 100}}, None, ledger([]), TODAY))

    def test_percent_and_net(self):
        pb = {"paid": {"A": 100.0, "B": 100.0}}
        out = payback.build(pb, MODEL, ledger([day("2026-11-16"), day("2026-11-17")]), TODAY)
        self.assertAlmostEqual(out["saved"], 120.0)
        self.assertAlmostEqual(out["net"], 120.0)
        self.assertAlmostEqual(out["pct"], 60.0)
        self.assertEqual(out["paid"], 200.0)
        self.assertEqual(out["gpus"], ["A", "B"])
        self.assertIsNone(out["paid_off_on"])
        self.assertFalse(out["has_energy"])

    def test_since_excludes_earlier_days_and_undated(self):
        pb = {"paid": {"A": 100.0}, "since": "2026-11-17"}
        led = ledger([day("2026-11-16"), day("2026-11-17")], undated=(1_000_000, 0))
        out = payback.build(pb, MODEL, led, TODAY)
        self.assertAlmostEqual(out["saved"], 60.0)

    def test_without_since_undated_counts_at_the_earliest_price(self):
        out = payback.build({"paid": {"A": 100.0}}, MODEL,
                            ledger([], undated=(1_000_000, 0)), TODAY)
        self.assertAlmostEqual(out["saved"], 10.0)

    def test_electricity_is_subtracted(self):
        pb = {"paid": {"A": 100.0}, "kwh_usd": 0.5}
        out = payback.build(pb, MODEL, ledger([day("2026-11-17", wh=2000.0)]), TODAY)   # 2 kWh = $1
        self.assertAlmostEqual(out["energy"], 1.0)
        self.assertAlmostEqual(out["net"], 59.0)
        self.assertTrue(out["has_energy"])

    def test_paid_off_date_and_ahead(self):
        pb = {"paid": {"A": 100.0}}
        out = payback.build(pb, MODEL, ledger([day("2026-11-15"), day("2026-11-16")]), TODAY)
        self.assertEqual(out["paid_off_on"], "2026-11-16")          # 60, then 120 >= 100
        self.assertAlmostEqual(out["ahead"], 20.0)
        self.assertGreaterEqual(out["pct"], 100.0)
        self.assertIsNone(out["eta_days"])

    def test_eta_from_the_last_thirty_days(self):
        pb = {"paid": {"A": 600.0}}
        days = [day(f"2026-11-{d:02d}") for d in range(1, 11)]       # 10 days * $60 = $600... paid off
        out = payback.build({"paid": {"A": 1200.0}}, MODEL, ledger(days), TODAY)
        self.assertAlmostEqual(out["net"], 600.0)
        # ledger starts 11-01, so 17 days elapsed: 600 / 17 per day; remaining 600 -> 17 days
        self.assertEqual(out["eta_days"], 17)

    def test_eta_not_diluted_over_days_that_never_existed(self):
        cheap = {"vendor": "acme", "id": "c", "label": "C", "tier": "flagship",
                 "history": [{"from": "2026-01-01", "in_per_m": 1.0, "out_per_m": 1.0}]}
        # 10M tokens over 3 days = $10, bought 5 days ago: 5 elapsed days -> $2/day
        days = [{"date": f"2026-11-{d}", "prompt": 2_000_000, "generated": 1_333_334}
                for d in (13, 14, 15)]
        out = payback.build({"paid": {"A": 1000.0}, "since": "2026-11-12"}, cheap, ledger(days), TODAY)
        self.assertEqual(out["eta_days"], 495)          # the old /30 gave ~2970

    def test_no_recent_activity_gives_no_eta(self):
        out = payback.build({"paid": {"A": 1000.0}}, MODEL, ledger([day("2026-01-05")]), TODAY)
        self.assertIsNone(out["eta_days"])

    def test_pct_never_negative(self):
        pb = {"paid": {"A": 100.0}, "kwh_usd": 5.0}
        out = payback.build(pb, MODEL, ledger([day("2026-11-17", wh=1_000_000.0)]), TODAY)
        self.assertEqual(out["pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
