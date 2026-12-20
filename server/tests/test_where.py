"""Run from the repo root: python3 server/tests/test_where.py
Where a title with no app named opens (20 Dec): a service the user pays for opens the title page directly; a title
only on another service gets a question instead of a YouTube search."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import where  # noqa: E402

CATALOGUE = {
    "chernobyl": [{"title": "Chernobyl", "year": 2019, "links": {"JioHotstar": "https://www.hotstar.com/in/1"}},
                  {"title": "Chernobyl: Abyss", "year": 2021, "links": {}}],
    "the social network": [{"title": "The Social Network", "year": 2010,
                            "links": {"Sony LIV": "https://www.sonyliv.com/movies/the-social-network-1"}}],
    "inception": [{"title": "Inception", "year": 2010, "links": {"Netflix": "https://www.netflix.com/title/7",
                                                               "JioHotstar": "https://www.hotstar.com/in/2"}}],
    "parasite": [{"title": "Parasite", "year": 2019, "links": {}},
                 {"title": "Parasyte -the maxim-", "year": 2014, "links": {"Netflix": "https://www.netflix.com/title/8"}}],
    "ted lasso": [{"title": "Ted Lasso", "year": 2020, "links": {"Apple TV": "https://tv.apple.com/show/3"}}],
    "dud": [{"title": "Dude", "year": 2018, "links": {"Netflix": "https://www.netflix.com/title/9"}}],  # 20 Dec
    "up": [{"title": "Up", "year": 2009, "links": {"JioHotstar": "https://www.hotstar.com/in/5"}},
           {"title": "Upgrade", "year": 2018, "links": {"Netflix": "https://www.netflix.com/title/10"}}],
    "big buck bunny": [{"title": "Big Buck Bunny", "year": 2008, "links": {"YouTube": "https://www.youtube.com/watch?v=4"}}],
}
where.lookup = lambda q, timeout=2.5: CATALOGUE.get(where._norm(q), [])

INSTALLED = ["Netflix", "Prime Video", "JioHotstar", "Sony LIV", "YouTube"]
MINE = ["Netflix", "Prime Video", "JioHotstar"]
CASES = {  # query, screen -> (app, have, installed) or None
    ("Chernobyl", ""): ("JioHotstar", True, None),
    ("The Social Network", ""): ("Sony LIV", False, True),
    ("Inception", ""): ("Netflix", True, None),
    ("Inception", "JioHotstar"): ("Netflix", True, None),  # the user's order, not the app on screen
    ("Parasite", ""): None,  # only a different title streams: Google TV's search, as before
    ("Ted Lasso", ""): ("Apple TV", False, False),
    ("Big Buck Bunny", ""): ("YouTube", True, None),
    ("Some Unknown Film", ""): None,
    ("Dud", ""): None,  # one word: "Dude" is a near miss, not the title said ("play it dude" heard as "Play Dud")
    ("Up", ""): ("JioHotstar", True, None),  # one word, exact: found, and "Upgrade" is not taken
}


def main() -> int:
    failed = []
    for (q, screen), want in CASES.items():
        o = where.offer(q, INSTALLED, MINE, screen)
        got = o and (o["app"], o["have"], o.get("installed"))
        if got != want:
            failed.append((q, screen, got, want))
    for f in failed:
        print("FAIL", f)
    print(f"{len(CASES) - len(failed)}/{len(CASES)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
