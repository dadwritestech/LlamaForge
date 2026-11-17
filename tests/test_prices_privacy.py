"""What someone paid for their GPUs, and their price settings, never leave the
owner's panel: not in the public config, not through the generic config route."""
import conftest_paths  # noqa: F401
import unittest

import config, network_policy

PRIVATE = ("payback", "price_refresh", "price_checked_at", "price_headline",
           "price_baselines", "price_hidden")


class PrivacyTest(unittest.TestCase):
    def test_not_in_the_public_key_list(self):
        for k in PRIVATE:
            self.assertNotIn(k, network_policy.PUBLIC_CONFIG_KEYS, k)

    def test_public_config_never_echoes_them(self):
        cfg = {**config.DEFAULTS, "payback": {"paid": {"RTX 5080": 1430.0}, "kwh_usd": 0.15}}
        out = network_policy.public_config(cfg)
        for k in PRIVATE:
            self.assertNotIn(k, out, k)
        self.assertNotIn("1430", repr(out))

    def test_generic_config_route_refuses_them(self):
        import routes
        for k in PRIVATE:
            self.assertNotIn(k, routes.CONFIG_WRITABLE, k)


if __name__ == "__main__":
    unittest.main()
