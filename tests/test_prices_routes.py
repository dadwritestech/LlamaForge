import conftest_paths  # noqa: F401
import json, os, shutil, tempfile, unittest
from unittest import mock

import config, prices

LEDGER = {"days": [{"date": "2026-11-16", "prompt": 1_000_000, "generated": 1_000_000}],
          "undated": {"prompt": 0, "generated": 0},
          "totals": {"prompt": 1_000_000, "generated": 1_000_000}, "first_seen": 0}
DOC = {"schema": 1, "updated": "2026-11-01",
       "models": [{"vendor": "acme", "id": "acme-big", "label": "Acme Big", "tier": "flagship",
                   "history": [{"from": "2026-01-01", "in_per_m": 10.0, "out_per_m": 50.0}],
                   "until": None, "source_url": "https://example.com"}],
       "plans": []}


class PricesRoutes(unittest.TestCase):
    def setUp(self):
        import routes
        self.routes = routes
        self._saved = (config.CONFIG, prices.CACHE, prices.BUNDLED)
        self.dir = tempfile.mkdtemp()
        config.CONFIG = os.path.join(self.dir, "config.json")
        prices.CACHE = os.path.join(self.dir, "prices.json")
        prices.BUNDLED = os.path.join(self.dir, "bundled.json")
        with open(prices.BUNDLED, "w", encoding="utf-8") as f:
            json.dump(DOC, f)
        p = mock.patch.object(routes.stats.TRACKER, "ledger", return_value=LEDGER)
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        config.CONFIG, prices.CACHE, prices.BUNDLED = self._saved
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_get_prices_payload(self):
        code, out = self.routes.get_prices(self.routes.Req(qs={"window": "all"}))
        self.assertEqual(code, 200)
        self.assertEqual(out["headline"]["id"], "acme-big")
        self.assertAlmostEqual(out["headline"]["usd"], 60.0)
        self.assertEqual(out["source"], "bundled")

    def test_history_prices_each_day_at_its_own_price(self):
        doc = json.loads(json.dumps(DOC))
        doc["models"][0]["history"] = [
            {"from": "2026-01-01", "in_per_m": 10.0, "out_per_m": 50.0},
            {"from": "2026-11-17", "in_per_m": 1.0, "out_per_m": 5.0}]
        with open(prices.BUNDLED, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        led = {"days": [{"date": "2026-11-16", "prompt": 1_000_000, "generated": 1_000_000},
                        {"date": "2026-11-17", "prompt": 1_000_000, "generated": 1_000_000}],
               "undated": {"prompt": 0, "generated": 0},
               "totals": {"prompt": 2_000_000, "generated": 2_000_000}, "first_seen": 0}
        with mock.patch.object(self.routes.stats.TRACKER, "ledger", return_value=led):
            _, out = self.routes.get_prices(self.routes.Req(qs={"window": "all"}))
        self.assertAlmostEqual(out["headline"]["usd"], 60.0 + 6.0)    # old price, then the cut

    def test_settings_body_must_be_an_object(self):
        with self.assertRaises(self.routes.ApiError) as cm:
            self.routes.post_prices_settings(self.routes.Req(body=["price_refresh"]))
        self.assertEqual(cm.exception.status, 400)

    def test_get_prices_starts_a_refresh_only_when_due(self):
        with mock.patch.object(prices, "refresh_async") as ra:
            self.routes.get_prices(self.routes.Req())
            ra.assert_not_called()                      # opt-in is off by default
            config.update({"price_refresh": True})
            self.routes.get_prices(self.routes.Req())
            ra.assert_called_once()

    def test_refresh_route(self):
        with mock.patch.object(prices, "refresh", return_value=(True, "prices updated to X")):
            code, out = self.routes.post_prices_refresh(self.routes.Req({}))
        self.assertEqual((code, out), (200, {"ok": True, "message": "prices updated to X"}))

    def test_settings_roundtrip(self):
        code, out = self.routes.post_prices_settings(self.routes.Req(
            {"price_refresh": True, "price_hidden": ["acme"], "price_headline": "acme-big"}))
        self.assertEqual(code, 200)
        c = config.load()
        self.assertEqual((c["price_refresh"], c["price_hidden"], c["price_headline"]),
                         (True, ["acme"], "acme-big"))
        self.assertEqual(out["applied"], ["price_headline", "price_hidden", "price_refresh"])

    def test_settings_refuse_unknown_keys(self):
        with self.assertRaises(self.routes.ApiError) as cm:
            self.routes.post_prices_settings(self.routes.Req({"router_api_key": "x"}))
        self.assertEqual(cm.exception.status, 400)

    def test_settings_report_partial_rejection(self):
        code, out = self.routes.post_prices_settings(self.routes.Req(
            {"price_refresh": True, "evil": 1}))
        self.assertEqual((code, out["rejected"]), (200, ["evil"]))

    def test_not_settable_through_the_generic_config_route(self):
        with self.assertRaises(self.routes.ApiError):
            self.routes.post_config(self.routes.Req({"price_refresh": True}))

    def test_payback_absent_until_a_price_is_entered(self):
        _, out = self.routes.get_prices(self.routes.Req())
        self.assertIsNone(out["payback"])

    def test_payback_settings_roundtrip_and_meter(self):
        code, out = self.routes.post_prices_settings(self.routes.Req(
            {"payback": {"paid": {"RTX 5080": 120.0}, "since": "2026-11-01", "kwh_usd": 0.0}}))
        self.assertEqual(out["applied"], ["payback"])
        _, got = self.routes.get_prices(self.routes.Req())
        self.assertEqual(got["payback_settings"]["paid"], {"RTX 5080": 120.0})
        self.assertAlmostEqual(got["payback"]["pct"], 50.0)      # $60 saved of $120
        self.assertEqual(got["payback"]["gpus"], ["RTX 5080"])

    def test_bad_payback_is_rejected(self):
        with self.assertRaises(self.routes.ApiError):
            self.routes.post_prices_settings(self.routes.Req({"payback": {"paid": {"A": -5}}}))

    def test_clearing_payback(self):
        self.routes.post_prices_settings(self.routes.Req({"payback": {"paid": {"A": 10.0}}}))
        self.routes.post_prices_settings(self.routes.Req({"payback": {}}))
        self.assertEqual(config.load()["payback"], {})
        _, got = self.routes.get_prices(self.routes.Req())
        self.assertIsNone(got["payback"])

    def test_gpu_names_come_from_telemetry(self):
        with mock.patch.object(self.routes._GPU_TELEMETRY, "get",
                               return_value=[{"name": "RTX 5080"}, {"index": 1}]):
            _, out = self.routes.get_prices(self.routes.Req())
        self.assertEqual(out["gpu_names"], ["RTX 5080"])

    def test_routes_are_registered(self):
        self.assertIs(self.routes.GET_ROUTES["/api/prices"], self.routes.get_prices)
        self.assertIs(self.routes.POST_ROUTES["/api/prices/refresh"], self.routes.post_prices_refresh)
        self.assertIs(self.routes.POST_ROUTES["/api/prices/settings"], self.routes.post_prices_settings)


if __name__ == "__main__":
    unittest.main()
