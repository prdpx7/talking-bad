"""Run from the repo root: python3 server/tests/test_guard.py
brain.not_meant: a key press or jump must fit the words; Hinglish commands with fillers must pass (20 Dec)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brain import not_meant  # noqa: E402

BLOCK = [("right", "Ql right now"), ("up", "are you up"), ("select", "full"), ("seek", "say my name"),
         ("volume_down", "it's raining here"), ("right", "Ollie ithun")]
PASS = [("up", "bhai 5 baar upar jao"), ("down", "oye thoda sa neeche kar do"), ("seek", "30 second wapas ja"),
        ("volume_up", "avaz badao"), ("select", "confirm selection"), ("right", "go right"),
        ("volume_up", "30 more", "volume_up"), ("seek", "10 minute forward")]


def main() -> int:
    failed = [c for c in BLOCK if not not_meant(*c)] + [c for c in PASS if not_meant(*c)]
    for c in failed:
        print(f"FAIL {c}")
    total = len(BLOCK) + len(PASS)
    print(f"{total - len(failed)}/{total} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
