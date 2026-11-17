import conftest_paths  # noqa: F401
import unittest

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


if __name__ == "__main__":
    unittest.main()
