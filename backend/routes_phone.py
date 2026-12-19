"""The phone page: pairing view and its settings.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import config, phone, router_ctl

import routes as R


def _phone_view(c):
    on = bool(c.get("phone_enabled")) and bool(c.get("phone_token"))
    port = c.get("phone_port", 8092)
    if not on:
        return {"enabled": False, "running": phone.running(), "port": port, "urls": []}
    host = phone.tailscale_host()       # a phone's mic needs HTTPS: tailscale serve gives it
    return {"enabled": True, "running": phone.running(), "port": port,
            "urls": phone.urls(port, c["phone_token"], router_ctl.lan_ip(), phone.tailnet_ips(), host),
            "https_cmd": f"tailscale serve --bg {port}" if host else ""}


def get_phone(req):
    """The phone remote's state and pairing links (token in the fragment)."""
    return 200, _phone_view(R.cfg())


def post_phone(req):
    """{enabled: bool} turns the phone listener on or off; {rotate: true} makes
    a new token, which unpairs every phone that has the old link."""
    b = req.body
    enabled, rotate = b.get("enabled"), b.get("rotate")
    if (enabled is None and rotate is None) or (enabled is not None and not isinstance(enabled, bool))             or (rotate is not None and rotate is not True):
        raise R.ApiError(400, "send {enabled: true|false} or {rotate: true}")
    c = R.cfg()
    changes = {}
    if rotate or (enabled and not c.get("phone_token")):
        changes["phone_token"] = phone.new_token()
    if enabled is not None:
        changes["phone_enabled"] = enabled
    c = config.update(changes)
    if enabled:
        if phone.start(R.cfg) is None:
            c = config.update({"phone_enabled": False})
            raise R.ApiError(409, "port %s is taken: change phone_port in config.json, or close what uses it"
                           % c.get("phone_port", 8092))
    elif enabled is False:
        phone.stop()
    return 200, _phone_view(c)
