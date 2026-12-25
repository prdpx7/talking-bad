"""Where a title streams, as a link that opens the title page in the TV app itself (no search hop).

"play How I Met Your Mother" with no app named used to search whatever app was on screen. This asks the
JustWatch catalogue (country from WHERE_COUNTRY, default IN) which services carry the title, keeps the ones
installed on the TV, and returns that app's own title link. The TV apps accept these links (checked with
`dumpsys package`: Netflix /title/*, Hotstar any www.hotstar.com path, Prime app.primevideo.com, Sony LIV
www.sonyliv.com). Only the title is sent; answers are cached for a week.

Choice: the app the user named, else the app on screen if it has the title, else PREFER order (find);
offer() follows the user's own order of services instead.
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
    req = urllib.request.Request(API, body, {"Content-Type": "application/json", "User-Agent": "talking-bad"})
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
        out.append({"title": n["content"]["title"], "year": n["content"].get("originalReleaseYear"), "links": links,
                    "type": n.get("objectType") or ""})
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


def exact(q: str) -> bool:
    """True when the catalogue has a title spelled exactly like this (case and punctuation aside)."""
    try:
        want = _norm(q).removeprefix("the ")
        return any(_norm(r["title"]).removeprefix("the ") == want for r in lookup(q))
    except Exception:  # noqa: BLE001
        return False


def cached(q: str) -> bool:
    """True when the catalogue answer for this title is already on disk (no network call to check it)."""
    with _lock:
        hit = _load().get(_norm(q))
    return bool(hit) and time.time() - hit["t"] < TTL_S


def warm(titles: list[str], gap_s: float = 1.0) -> None:
    """Look titles up in the background, one at a time, so picking among them never waits on the network."""
    def run():
        for t in titles:
            if not cached(t):
                try:
                    lookup(t, timeout=5)
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(gap_s)
    threading.Thread(target=run, daemon=True).start()


def _best(q: str) -> dict | None:
    """The catalogue entry that is the title the user said and that streams somewhere, or None."""
    try:
        results = lookup(q)
    except Exception:  # noqa: BLE001 - offline or the API changed: fall back to app search
        return None
    want = _norm(q)
    one_word = len(want.split()) == 1
    best, score = None, 0.0
    for r in results:
        title = _norm(r["title"])
        s = SequenceMatcher(None, want, title).ratio()
        if len(want) >= 5 and (title.startswith(want + " ") or want.startswith(title + " ")):
            s = max(s, 0.9)  # "scam 1992" -> "scam 1992 the harshad mehta story"
        if one_word and title.removeprefix("the ") != want.removeprefix("the "):
            continue  # one word: a near miss is another title, or a mishearing ("dud" -> "Dude")
        if r["links"] and s > score:
            best, score = r, s
    return best if best and score >= 0.75 else None  # else not the title the user said


def search_text(entry: dict) -> str:
    """What to type into Google TV's search: the title plus "movie" or "show". A bare title that reads like
    chat makes Google's assistant answer aloud (20 Dec: "Dude" got a spoken "Ho Ho Ho"; "Dude movie" went
    straight to results, silent). Entries cached before the type was kept get the bare title."""
    kind = {"MOVIE": "movie", "SHOW": "show"}.get(entry.get("type") or "", "")
    return f'{entry["title"]} {kind}'.strip()


def find(q: str, installed: list[str], named: str = "", screen: str = "") -> dict | None:
    """{"app", "url", "title"} for the best match, or None (then the caller searches as before)."""
    best = _best(q)
    if not best:
        return None
    have = [a for a in best["links"] if a in installed]
    if named:
        have = [a for a in have if a == named]
    elif screen in have:
        have = [screen]
    if not have:
        return None
    app = min(have, key=lambda a: PREFER.index(a) if a in PREFER else 99)
    return {"app": app, "url": best["links"][app], "title": best["title"], "search": search_text(best)}


def offer(q: str, installed: list[str], mine: list[str], screen: str = "") -> dict | None:
    """Where to play a title when no app was named (20 Dec: "The Social Network" is only on Sony LIV, which the
    user does not pay for, and Google TV's search gave up and opened YouTube).
    {"app", "url", "title", "have": True} when a service in `mine` (paid for, best first) or free YouTube has it;
    "have": False when only other services do, with "installed" saying whether that app is on the TV;
    None when the catalogue does not know the title (then Google TV's search, as before)."""
    best = _best(q)
    if not best:
        return None
    links = best["links"]
    ok = [a for a in links if a in installed and (a in mine or a == "YouTube")]
    if ok:
        app = min(ok, key=lambda a: mine.index(a) if a in mine else 99)  # the user's order, not the open app
        return {"app": app, "url": links[app], "title": best["title"], "have": True, "search": search_text(best)}
    rank = sorted(links, key=lambda a: (a not in installed, PREFER.index(a) if a in PREFER else 99))
    if not rank:
        return None
    app = rank[0]
    return {"app": app, "url": links[app], "title": best["title"], "have": False, "installed": app in installed,
            "search": search_text(best)}


def prefetch(q: str) -> None:
    """Look a suggested title up in the background, so "play it" finds it cached."""
    threading.Thread(target=lambda: _best(q), daemon=True).start()
