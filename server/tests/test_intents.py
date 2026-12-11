"""Run from server/: python tests/test_intents.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from intents import parse  # noqa: E402

CASES = {
    "Open Netflix": "open_app", "net flicks": "open_app", "launch YouTube.": "open_app",
    "open youtube music": "open_app", "Jellyfin": "open_app", "jelly fin": "open_app",
    "play something on prime video": "open_app",
    "volume up": "volume_up", "make it louder": "volume_up", "turn it down": "volume_down",
    "set volume to 20": "volume_set", "volume 35": "volume_set", "mute": "mute", "unmute": "unmute",
    "pause": "pause", "resume": "play", "go home": "home", "go back": "back",
    "turn off the TV": "power_off", "what's the weather": "unknown", "what time is it": "unknown", "": "none",
}


def main() -> int:
    failed = [(t, parse(t).name, want) for t, want in CASES.items() if parse(t).name != want]
    if parse("open youtube music").reply != "Opening YouTube Music.":
        failed.append(("open youtube music", parse("open youtube music").reply, "reply 'Opening YouTube Music.'"))
    for text, got, want in failed:
        print(f"FAIL {text!r}: got {got}, want {want}")
    print(f"{len(CASES) - len(failed)}/{len(CASES)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
