"""Cleans evenings files before training (review, 20 Dec).

- Drops an evening with a power_off label on a line the server's POWER_OFF check would block ("Off kar do", "main
  so jaata hoon"): the model should not learn to want what the server never does.
- Drops an evening where "play it" / "play the second one" follows a search, app or web turn instead of the
  suggestion: then "it" is ambiguous and the gold (the suggestion) may be wrong.
- Gives a noisy command turn its clean line back when the speech-to-text version lost the meaning (the key check
  fails for it, or under 30% of its words survive): an action guessed from garble teaches guessing.

Run: cd voice/teacher && uv run clean_evenings.py IN OUT   (files in data/brain)
"""

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "server"))
import brain  # noqa: E402
from edge_server import POWER_OFF  # noqa: E402

TITLE_TURN = {"search", "open_app", "web_search"}


def words(t: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", t.lower()))


def clean(e: dict) -> tuple[dict | None, int]:
    turns, restored = e["turns"], 0
    for i, t in enumerate(turns):
        a = t["decision"].get("action")
        if a == "power_off" and not POWER_OFF.search(t["user"].lower()):
            return None, 0
        if t.get("kind") in ("play_it", "play_nth"):
            j = i - 1
            while j >= 0 and turns[j].get("kind") not in ("suggest", "suggest_multi"):
                if turns[j]["decision"].get("action") in TITLE_TURN:
                    return None, 0
                j -= 1
        h = t.get("heard")
        if h and a not in ("chat", None) and (brain.not_meant(a, h) or
                                              len(words(h) & words(t["user"])) / max(1, len(words(t["user"]))) < 0.3):
            del t["heard"]
            restored += 1
    return e, restored


def main() -> int:
    src, dst = REPO / "data" / "brain" / sys.argv[1], REPO / "data" / "brain" / sys.argv[2]
    evs = [json.loads(x) for x in open(src)]
    out, restored = [], 0
    for e in evs:
        c, r = clean(e)
        restored += r
        if c:
            out.append(c)
    dst.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in out))
    print(f"{sys.argv[1]}: kept {len(out)} of {len(evs)} evenings, clean line restored on {restored} turns -> {sys.argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
