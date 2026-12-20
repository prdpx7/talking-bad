"""Run from the repo root: python3 server/tests/test_follow_up.py
"Play the suggestion" follow-ups, including real mishearings from 19 Dec."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from edge_server import follow_up_rule  # noqa: E402

PLAY = [
    "alright then, play it", "play it", "yes", "haan chalao", "play your recommendation", "okay so play that one",
    "play the one you suggested", "Dude, play the movie which you recommended.", "I said play it", "bro just play it now",
    "play what you just suggested",
    "Ollie ithun, play it",                      # "alright then, play it", misheard
    "I'm saying alright then, play it",          # a lead-in before "play it"
    "Dude play The Movie Vichyra Commanded",     # "the movie which you recommended", misheard
    "Play it dude.", "play that bro", "yes bro", "play it now man",  # a word to the character after it (20 Dec)
    "Play dude",                                 # "play it dude" with "it" lost (heard as "Play Dud")
]
NOT_PLAY = [
    "play Stranger Things", "play the godfather", "pause it", "stop it", "what did you recommend", "play Commando",
    "why did you suggest that", "no don't play it", "I don't want to play it", "play something else", "open Netflix",
    "recommend a movie", "can you play some music", "search for the godfather and play it", "play Netflix", "",
    # review, 20 Dec
    "I can't play it", "who told you to play it", "how do I play it", "pause it then play it",
    "play anything except the one you recommended", "play the movie my friend suggested", "play the trailer you suggested",
    "play the second one you suggested", "play the last one you recommended",
    "play Iron Man", "play Inception bro",
]


def main() -> int:
    failed = [(t, "play") for t in PLAY if not follow_up_rule(t)] + \
             [(t, "no rule") for t in NOT_PLAY if follow_up_rule(t)]
    for text, want in failed:
        print(f"FAIL {text!r}: want {want}, got {follow_up_rule(text) or 'no rule'}")
    total = len(PLAY) + len(NOT_PLAY)
    print(f"{total - len(failed)}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
