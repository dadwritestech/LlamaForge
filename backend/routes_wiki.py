"""The wiki: docs, profiles and export.

Split out of routes.py. Shared state and helpers stay there and are reached
as R.<name> at call time, so a test patching routes.<name> still reaches this
code; routes.py re-imports every handler here for its route tables.
"""
import wiki

import routes as R


def get_wiki_docs(req):
    return 200, {"docs": wiki.list_docs()}


def get_wiki_doc(req):
    name = req.q("name")
    return 200, {"name": name, "text": wiki.read_doc(name)}


def get_wiki_profiles(req):
    return 200, {"profiles": wiki.get_profiles()}


def get_wiki_preview(req):
    return 200, {"text": wiki.compose(req.q("profile"))}


def post_wiki_doc(req):
    try:
        wiki.write_doc(req.body.get("name", ""), req.body.get("text", ""))
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"ok": True, "docs": wiki.list_docs()}


def post_wiki_doc_delete(req):
    try:
        ok = wiki.delete_doc(req.body.get("name", ""))
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"ok": ok, "docs": wiki.list_docs()}


def post_wiki_profile(req):
    try:
        profs = wiki.save_profile(req.body.get("name", ""), req.body.get("docs", []),
                                  req.body.get("description", ""))
    except ValueError as e:
        raise R.ApiError(400, str(e))
    return 200, {"ok": True, "profiles": profs}


def post_wiki_profile_delete(req):
    return 200, {"ok": wiki.delete_profile(req.body.get("name", "")),
                 "profiles": wiki.get_profiles()}


def post_wiki_active(req):
    wiki.set_active(req.body.get("model", ""), req.body.get("profile", ""))
    return 200, {"ok": True}


def post_wiki_export(req):
    out = R._wiki_export(req.body)
    return (400 if out.get("error") else 200), out
