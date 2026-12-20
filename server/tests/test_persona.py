"""Run from the repo root: python3 server/tests/test_persona.py
The persona's name is taken off only where it addresses the character (20 Dec). Names come from data/personas.toml."""

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
import brain  # noqa: E402


def main() -> int:
    path = ROOT / "data" / "personas.toml"
    if not path.exists():
        print("skipped: no data/personas.toml")
        return 0
    cfg = tomllib.load(open(path, "rb"))
    b = brain.Brain(cfg, "")
    n = next(x for p in cfg["persona"].values() for x in p.get("names", []) if " " not in x).title()
    cases = {f"Hey {n}, open Netflix": "Hey open Netflix", f"{n}, open Netflix": "open Netflix",
             f"Is {n} Smith available?": f"Is {n} Smith available", f"What is {n} Smith doing": f"What is {n} Smith doing",
             f"I'll recommend a good movie {n}": "I'll recommend a good movie", f"{n} mute, please": "mute, please",
             f"{n} pause, then play it": "pause, then play it",
             f"I need to talk to {n} Smith": f"I need to talk to {n} Smith"}
    failed = [(t, b.pick_persona(t)[1], want) for t, want in cases.items() if b.pick_persona(t)[1] != want]
    for t, got, want in failed:
        print(f"FAIL {t!r}: got {got!r}, want {want!r}")
    print(f"{len(cases) - len(failed)}/{len(cases)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
