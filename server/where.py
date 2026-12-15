"""Where a title streams, as a link that opens the title page in the TV app itself (no search hop).

"play How I Met Your Mother" with no app named used to search whatever app was on screen. This asks the
JustWatch catalogue (country from WHERE_COUNTRY, default IN) which services carry the title, keeps the ones
installed on the TV, and returns that app's own title link. The TV apps accept these links (checked with
`dumpsys package`: Netflix /title/*, Hotstar any www.hotstar.com path, Prime app.primevideo.com, Sony LIV
www.sonyliv.com). Only the title is sent; answers are cached for a week.

Choice: the app the user named, else the app on screen if it has the title, else PREFER order.
"""

import json
import os
import re
import threading
import time
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

COUNTRY = os.environ.get("WHERE_COUNTRY", "IN")
CACHE = Path(os.environ.get("WHERE_CACHE", "where-cache.json"))
TTL_S = 7 * 24 * 3600
API = "https://apis.justwatch.com/graphql"
QUERY = ("query S($q:String!,$c:Country!){popularTitles(country:$c,first:5,filter:{searchQuery:$q}){edges{node{"
         "objectType content(country:$c,language:\"en\"){title originalReleaseYear} "
         "offers(country:$c,platform:WEB){monetizationType standardWebURL package{technicalName}}}}}}")
# JustWatch service -> our app name (brain.APP_NAMES values)
SERVICES = {"jiohotstar": "JioHotstar", "hotstar": "JioHotstar", "netflix": "Netflix",
            "amazonprimevideo": "Prime Video", "amazonprimevideowithads": "Prime Video", "sonyliv": "Sony LIV",
            "crunchyroll": "Crunchyroll", "appletvplus": "Apple TV", "youtube": "YouTube"}
PREFER = ["JioHotstar", "Netflix", "Prime Video", "Sony LIV", "Crunchyroll", "Apple TV", "YouTube"]
WATCH = {"FLATRATE", "ADS", "FREE"}  # included in a plan or free; not rent/buy
_lock = threading.Lock()


def _norm(t: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def _load() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return {}


def _fetch(q: str, timeout: float) -> list[dict]:
    body = json.dumps({"query": QUERY, "variables": {"q": q, "c": COUNTRY}}).encode()
    req = urllib.request.Request(API, body, {"Content-Type": "application/json", "User-Agent": "tv-voice"})
    data = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    out = []
    for e in data["data"]["popularTitles"]["edges"]:
        n = e["node"]
        links = {}
        for o in n.get("offers") or []:
            if o["monetizationType"] not in WATCH:
                continue
            tech, url = o["package"]["technicalName"], o["standardWebURL"] or ""
            if tech == "vimoviesandtv" and "/hs-" in url:  # Vi resells Hotstar titles: same id
                tech, url = "jiohotstar", "https://www.hotstar.com/in/" + url.rsplit("/hs-", 1)[1]
            app = SERVICES.get(tech)
            if app and url and app not in links:
                links[app] = url.replace("http://", "https://")
        out.append({"title": n["content"]["title"], "year": n["content"].get("originalReleaseYear"), "links": links})
    return out


def lookup(q: str, timeout: float = 2.5) -> list[dict]:
    key = _norm(q)
    with _lock:
        cache = _load()
        hit = cache.get(key)
    if hit and time.time() - hit["t"] < TTL_S:
        return hit["r"]
    r = _fetch(q, timeout)
    with _lock:
        cache = _load()
        cache[key] = {"t": time.time(), "r": r}
        CACHE.write_text(json.dumps(cache, ensure_ascii=False))
    return r


def find(q: str, installed: list[str], named: str = "", screen: str = "") -> dict | None:
    """{"app", "url", "title"} for the best match, or None (then the caller searches as before)."""
    try:
        results = lookup(q)
    except Exception:  # noqa: BLE001 - offline or the API changed: fall back to app search
        return None
    want = _norm(q)
    best, score = None, 0.0
    for r in results:
        title = _norm(r["title"])
        s = SequenceMatcher(None, want, title).ratio()
        if len(want) >= 5 and (title.startswith(want + " ") or want.startswith(title + " ")):
            s = max(s, 0.9)  # "scam 1992" -> "scam 1992 the harshad mehta story"
        if r["links"] and s > score:
            best, score = r, s
    if not best or score < 0.75:  # not the title the user said
        return None
    have = [a for a in best["links"] if a in installed]
    if named:
        have = [a for a in have if a == named]
    elif screen in have:
        have = [screen]
    if not have:
        return None
    app = min(have, key=lambda a: PREFER.index(a) if a in PREFER else 99)
    return {"app": app, "url": best["links"][app], "title": best["title"]}
