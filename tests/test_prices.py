import conftest_paths  # noqa: F401
import json, os, unittest
from unittest import mock

import prices


def model(**kw):
    m = {"vendor": "acme", "id": "acme-big", "label": "Acme Big", "tier": "flagship",
         "history": [{"from": "2026-01-01", "in_per_m": 10.0, "out_per_m": 50.0}],
         "until": None, "source_url": "https://example.com/p"}
    m.update(kw)
    return m


def doc(**kw):
    d = {"schema": 1, "updated": "2026-11-01", "models": [model()],
         "plans": [{"vendor": "acme", "id": "acme-plus", "label": "Acme Plus",
                    "monthly_usd": 20.0}]}
    d.update(kw)
    return d


class ValidateTest(unittest.TestCase):
    def test_good_doc_passes(self):
        self.assertEqual(prices.validate(doc()), "")

    def test_not_an_object(self):
        self.assertNotEqual(prices.validate([]), "")
        self.assertNotEqual(prices.validate(None), "")

    def test_wrong_schema(self):
        self.assertNotEqual(prices.validate(doc(schema=2)), "")

    def test_bad_updated_date(self):
        self.assertNotEqual(prices.validate(doc(updated="yesterday")), "")
        self.assertNotEqual(prices.validate(doc(updated="2026-13-40")), "")

    def test_bad_prices_are_rejected(self):
        for bad in (-1, 0, float("nan"), float("inf"), True, "3", None, 10 ** 9):
            m = model(history=[{"from": "2026-01-01", "in_per_m": bad, "out_per_m": 1.0}])
            self.assertNotEqual(prices.validate(doc(models=[m])), "", repr(bad))

    def test_history_must_ascend_and_have_dates(self):
        h = [{"from": "2026-06-01", "in_per_m": 1.0, "out_per_m": 2.0},
             {"from": "2026-01-01", "in_per_m": 1.0, "out_per_m": 2.0}]
        self.assertNotEqual(prices.validate(doc(models=[model(history=h)])), "")
        h2 = [{"from": "June", "in_per_m": 1.0, "out_per_m": 2.0}]
        self.assertNotEqual(prices.validate(doc(models=[model(history=h2)])), "")
        self.assertNotEqual(prices.validate(doc(models=[model(history=[])])), "")

    def test_duplicate_ids_and_bad_tier(self):
        self.assertNotEqual(prices.validate(doc(models=[model(), model()])), "")
        self.assertNotEqual(prices.validate(doc(models=[model(tier="premium")])), "")

    def test_bad_until(self):
        self.assertNotEqual(prices.validate(doc(models=[model(until="soon")])), "")
        self.assertEqual(prices.validate(doc(models=[model(until="2026-09-01")])), "")

    def test_count_limits(self):
        many = [model(id=f"m{i}") for i in range(prices.MAX_MODELS + 1)]
        self.assertNotEqual(prices.validate(doc(models=many)), "")
        self.assertNotEqual(prices.validate(doc(models=[])), "")

    def test_plans_are_validated(self):
        bad = [{"vendor": "acme", "id": "p", "label": "P", "monthly_usd": -5}]
        self.assertNotEqual(prices.validate(doc(plans=bad)), "")
        self.assertEqual(prices.validate(doc(plans=[])), "")


TWO = model(history=[{"from": "2026-01-01", "in_per_m": 10.0, "out_per_m": 50.0},
                     {"from": "2026-06-01", "in_per_m": 5.0, "out_per_m": 25.0}])
ONE_M = {"prompt": 1_000_000, "generated": 1_000_000}


class PriceAtTest(unittest.TestCase):
    def test_current_when_no_day(self):
        e, approx = prices.price_at(TWO)
        self.assertEqual((e["in_per_m"], approx), (5.0, False))

    def test_before_first_known_price_is_approximate(self):
        e, approx = prices.price_at(TWO, "2025-12-31")
        self.assertEqual((e["in_per_m"], approx), (10.0, True))

    def test_between_entries_uses_the_earlier(self):
        e, approx = prices.price_at(TWO, "2026-05-31")
        self.assertEqual((e["in_per_m"], approx), (10.0, False))

    def test_boundary_day_uses_the_new_price(self):
        e, _ = prices.price_at(TWO, "2026-06-01")
        self.assertEqual(e["in_per_m"], 5.0)


class EstimateTest(unittest.TestCase):
    def day(self, d, **kw):
        return {"date": d, **ONE_M, **kw}

    def test_price_change_mid_window(self):
        days = [self.day("2026-05-31"), self.day("2026-06-01")]
        r = prices.estimate_model(TWO, days, None, None)
        self.assertAlmostEqual(r["usd"], 60.0 + 30.0)
        self.assertFalse(r["approx"])

    def test_since_filters_days(self):
        days = [self.day("2026-05-31"), self.day("2026-06-01")]
        r = prices.estimate_model(TWO, days, None, "2026-06-01")
        self.assertAlmostEqual(r["usd"], 30.0)

    def test_undated_tokens_count_only_without_since(self):
        undated = {"prompt": 1_000_000, "generated": 0}
        r = prices.estimate_model(TWO, [], undated, None)
        self.assertAlmostEqual(r["usd"], 10.0)      # earliest known price
        self.assertTrue(r["approx"])
        r2 = prices.estimate_model(TWO, [], undated, "2026-01-01")
        self.assertEqual(r2["usd"], 0.0)

    def test_zero_and_missing_fields(self):
        self.assertEqual(prices.estimate_model(TWO, [], None, None)["usd"], 0.0)
        r = prices.estimate_model(TWO, [{"date": "2026-06-01"}], {}, None)
        self.assertEqual(r["usd"], 0.0)

    def test_day_before_first_price_is_approximate(self):
        r = prices.estimate_model(TWO, [self.day("2025-12-01")], None, None)
        self.assertAlmostEqual(r["usd"], 60.0)
        self.assertTrue(r["approx"])


from datetime import date

MINI = model(id="acme-mini", label="Acme Mini", tier="budget",
             history=[{"from": "2026-01-01", "in_per_m": 1.0, "out_per_m": 5.0}])
TABLE = doc(models=[model(), MINI])
LEDGER = {"days": [{"date": "2026-11-16", "prompt": 1_000_000, "generated": 1_000_000},
                   {"date": "2026-11-17", "prompt": 1_000_000, "generated": 1_000_000}],
          "undated": {"prompt": 0, "generated": 0},
          "totals": {"prompt": 2_000_000, "generated": 2_000_000},
          "first_seen": 0}
CFG = {"price_refresh": False, "price_checked_at": 0, "price_headline": "",
       "price_baselines": {}, "price_hidden": []}
TODAY = date(2026, 11, 17)


def payload(window="all", **cfg):
    return prices.build_payload(TABLE, "bundled", {**CFG, **cfg}, LEDGER, window, TODAY, 1000.0)


class WindowTest(unittest.TestCase):
    def test_since_dates(self):
        self.assertEqual(prices.window_since("today", TODAY), "2026-11-17")
        self.assertEqual(prices.window_since("7d", TODAY), "2026-11-11")
        self.assertEqual(prices.window_since("30d", TODAY), "2026-10-19")
        self.assertIsNone(prices.window_since("all", TODAY))
        self.assertIsNone(prices.window_since("bogus", TODAY))


class PayloadTest(unittest.TestCase):
    def test_all_window_prices_every_day(self):
        p = payload("all")
        by = {c["id"]: c for c in p["chips"]}
        self.assertAlmostEqual(by["acme-big"]["usd"], 120.0)
        self.assertAlmostEqual(by["acme-mini"]["usd"], 12.0)
        self.assertEqual(p["headline"]["id"], "acme-big")      # cheapest flagship
        self.assertEqual(p["totals"], {"prompt": 2_000_000, "generated": 2_000_000})
        self.assertEqual(p["window"], "all")

    def test_today_window(self):
        p = payload("today")
        self.assertAlmostEqual(p["headline"]["usd"], 60.0)
        self.assertEqual(p["totals"], {"prompt": 1_000_000, "generated": 1_000_000})

    def test_unknown_window_falls_back_to_all(self):
        self.assertEqual(payload("bogus")["window"], "all")

    def test_hidden_vendor_drops_chips_but_not_the_headline(self):
        p = payload(price_hidden=["acme"])
        self.assertEqual(p["chips"], [])
        self.assertEqual(p["headline"]["id"], "acme-big")

    def test_baseline_pin_shows_one_model_per_vendor(self):
        p = payload(price_baselines={"acme": "acme-mini"})
        self.assertEqual([c["id"] for c in p["chips"]], ["acme-mini"])

    def test_unknown_baseline_pin_is_ignored(self):
        p = payload(price_baselines={"acme": "nope"})
        self.assertEqual(len(p["chips"]), 2)

    def test_pinned_headline_and_unknown_pin(self):
        self.assertEqual(payload(price_headline="acme-mini")["headline"]["id"], "acme-mini")
        self.assertEqual(payload(price_headline="nope")["headline"]["id"], "acme-big")

    def test_metadata(self):
        p = payload(price_refresh=True)
        self.assertEqual((p["updated"], p["source"], p["refresh_enabled"]),
                         ("2026-11-01", "bundled", True))
        self.assertEqual(len(p["models"]), 2)
        self.assertEqual(p["plans"][0]["id"], "acme-plus")
        self.assertEqual(p["settings"], {"headline": "", "baselines": {}, "hidden": []})
        self.assertEqual(p["gpu_names"], [])

    def test_gpu_names_pass_through(self):
        p = prices.build_payload(TABLE, "bundled", CFG, LEDGER, "all", TODAY, 1000.0,
                                 gpu_names=["RTX 5080"])
        self.assertEqual(p["gpu_names"], ["RTX 5080"])


import json, os, shutil, tempfile

import config


class TempEnv(unittest.TestCase):
    """config.json, the cache file and the bundled seed all live in a tempdir."""

    def setUp(self):
        self._saved = (config.CONFIG, prices.CACHE, prices.BUNDLED)
        self.dir = tempfile.mkdtemp()
        config.CONFIG = os.path.join(self.dir, "config.json")
        prices.CACHE = os.path.join(self.dir, "prices.json")
        prices.BUNDLED = os.path.join(self.dir, "bundled.json")
        self.write(prices.BUNDLED, doc(updated="2026-11-01"))

    def tearDown(self):
        config.CONFIG, prices.CACHE, prices.BUNDLED = self._saved
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, path, d):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f)


class LoadTest(TempEnv):
    def test_bundled_when_no_cache(self):
        d, src = prices.load()
        self.assertEqual((d["updated"], src), ("2026-11-01", "bundled"))

    def test_newer_cache_wins(self):
        self.write(prices.CACHE, doc(updated="2026-11-10"))
        d, src = prices.load()
        self.assertEqual((d["updated"], src), ("2026-11-10", "cached"))

    def test_newer_bundle_beats_an_old_cache(self):
        self.write(prices.CACHE, doc(updated="2026-10-01"))
        d, src = prices.load()
        self.assertEqual((d["updated"], src), ("2026-11-01", "bundled"))

    def test_corrupt_cache_is_ignored(self):
        with open(prices.CACHE, "w") as f:
            f.write("{not json")
        self.assertEqual(prices.load()[1], "bundled")
        self.write(prices.CACHE, doc(schema=9, updated="2026-12-01"))
        self.assertEqual(prices.load()[1], "bundled")


class RefreshTest(TempEnv):
    def fetch_of(self, d):
        raw = d if isinstance(d, bytes) else json.dumps(d).encode()
        return lambda url: raw

    def test_good_feed_is_cached_and_stamped(self):
        ok, msg = prices.refresh(self.fetch_of(doc(updated="2026-11-12")), now=lambda: 5000.0)
        self.assertTrue(ok, msg)
        with open(prices.CACHE, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["updated"], "2026-11-12")
        self.assertEqual(config.load()["price_checked_at"], 5000.0)

    def test_invalid_json_keeps_last_good(self):
        ok, _ = prices.refresh(self.fetch_of(b"<html>"), now=lambda: 7.0)
        self.assertFalse(ok)
        self.assertFalse(os.path.exists(prices.CACHE))
        self.assertEqual(config.load()["price_checked_at"], 7.0)   # attempt is recorded

    def test_rejected_by_validation(self):
        ok, msg = prices.refresh(self.fetch_of(doc(schema=2, updated="2026-12-01")))
        self.assertFalse(ok)
        self.assertIn("rejected", msg)
        self.assertFalse(os.path.exists(prices.CACHE))

    def test_older_than_current_is_refused(self):
        ok, msg = prices.refresh(self.fetch_of(doc(updated="2026-10-01")))
        self.assertFalse(ok)
        self.assertIn("older", msg)

    def test_future_dated_feed_is_refused(self):
        ok, msg = prices.refresh(self.fetch_of(doc(updated="2099-01-01")))
        self.assertFalse(ok)
        self.assertIn("future", msg)
        self.assertFalse(os.path.exists(prices.CACHE))

    def test_unloadable_current_table_is_reported_not_raised(self):
        with mock.patch.object(prices, "load", side_effect=RuntimeError("table missing")):
            ok, msg = prices.refresh(self.fetch_of(doc(updated="2026-11-12")))
        self.assertEqual((ok, msg), (False, "table missing"))

    def test_non_dict_settings_body_is_rejected(self):
        for bad in ([1], "x", 5):
            self.assertEqual(prices.clean_settings(bad), ({}, ["body"]))

    def test_network_error_is_reported_and_stamped(self):
        def boom(url):
            raise OSError("down")
        ok, msg = prices.refresh(boom, now=lambda: 9.0)
        self.assertFalse(ok)
        self.assertEqual(config.load()["price_checked_at"], 9.0)

    def test_oversized_feed_is_refused(self):
        ok, msg = prices.refresh(self.fetch_of(b"x" * (prices.MAX_BYTES + 1)))
        self.assertFalse(ok)
        self.assertIn("large", msg)


class DueTest(unittest.TestCase):
    def test_due(self):
        day = 86400
        self.assertFalse(prices.due({"price_refresh": False, "price_checked_at": 0}, 10 * day))
        self.assertTrue(prices.due({"price_refresh": True, "price_checked_at": 0}, 10 * day))
        self.assertFalse(prices.due({"price_refresh": True, "price_checked_at": 9 * day}, 10 * day))
        self.assertTrue(prices.due({"price_refresh": True, "price_checked_at": 2 * day}, 10 * day))


class DefaultsTest(TempEnv):
    def test_defaults_exist_and_do_not_alias(self):
        c = config.load()
        self.assertEqual((c["price_refresh"], c["price_checked_at"], c["price_headline"]),
                         (False, 0, ""))
        c["price_baselines"]["x"] = "y"
        c["price_hidden"].append("z")
        c["payback"]["paid"] = {"gpu": 1}
        c2 = config.load()
        self.assertEqual((c2["price_baselines"], c2["price_hidden"], c2["payback"]), ({}, [], {}))


class CleanSettingsTest(unittest.TestCase):
    def test_accepts_valid_values(self):
        ok, bad = prices.clean_settings({"price_refresh": True, "price_headline": "acme-big",
                                         "price_baselines": {"acme": "acme-mini"},
                                         "price_hidden": ["openai"]})
        self.assertEqual(bad, [])
        self.assertEqual(ok["price_refresh"], True)
        self.assertEqual(ok["price_baselines"], {"acme": "acme-mini"})

    def test_rejects_wrong_types_and_unknown_keys(self):
        ok, bad = prices.clean_settings({"price_refresh": "yes", "price_headline": 5,
                                         "price_baselines": {"a": 1}, "price_hidden": "acme",
                                         "evil": 1})
        self.assertEqual(ok, {})
        self.assertEqual(sorted(bad), ["evil", "price_baselines", "price_headline",
                                       "price_hidden", "price_refresh"])

    def test_payback_is_cleaned_and_validated(self):
        ok, bad = prices.clean_settings({"payback": {"paid": {"A": 10, "B": 0}, "since": ""}})
        self.assertEqual((ok["payback"], bad), ({"paid": {"A": 10.0}, "since": ""}, []))
        ok, bad = prices.clean_settings({"payback": {"paid": {"A": -1}}})
        self.assertEqual((ok, bad), ({}, ["payback"]))

    def test_size_limits(self):
        big = {f"v{i}": "x" for i in range(60)}
        ok, bad = prices.clean_settings({"price_baselines": big, "price_hidden": ["a"] * 60})
        self.assertEqual(ok, {})
        self.assertEqual(len(bad), 2)


class BundledSeedTest(unittest.TestCase):
    def test_bundled_seed_is_valid(self):
        with open(os.path.join(os.path.dirname(prices.__file__), "prices_bundled.json"),
                  encoding="utf-8") as f:
            seed = json.load(f)
        self.assertEqual(prices.validate(seed), "")


if __name__ == "__main__":
    unittest.main()
