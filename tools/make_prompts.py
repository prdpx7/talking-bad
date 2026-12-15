"""Writes prompts for a recorded test set: what the user says into the TV remote, with the exact label.

Each prompt carries the expected decision (persona, action, app, query, level), so one recording session
labels both speech-to-text (text) and the command layer (decision). Local words (titles, call names, app
names) come from VOCAB (default data/collect/vocab.toml), so nothing personal is tracked.

Run: python3 tools/make_prompts.py [--n 300] [--vocab data/collect/vocab.toml] > data/collect/prompts.jsonl
"""
import argparse
import json
import random
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
APP_LABEL = {"Hotstar": "JioHotstar", "Prime": "Prime Video"}  # spoken name -> app label

# (template, action, level). {app} {t} {n} are filled in.
TEMPLATES = [
    ("{app} kholo", "open_app", 0), ("open {app}", "open_app", 0), ("{app} chala do", "open_app", 0),
    ("{app} on karo", "open_app", 0), ("{app} lagao", "open_app", 0),
    ("play {t}", "search", 0), ("{t} lagao", "search", 0), ("{t} chala do", "search", 0),
    ("play {t} on {app}", "search", 0), ("{app} pe {t} lagao", "search", 0), ("{t} dikhao", "search", 0),
    ("volume badha do", "volume_up", 0), ("awaaz badhao", "volume_up", 0), ("volume up", "volume_up", 0),
    ("volume kam karo", "volume_down", 0), ("awaaz kam kar", "volume_down", 0), ("reduce the volume", "volume_down", 0),
    ("volume {n} karo", "volume_set", -1), ("set volume to {n}", "volume_set", -1), ("mute karo", "mute", 0),
    ("unmute", "unmute", 0),
    ("upar jao", "up", 1), ("neeche jao", "down", 1), ("{k} baar neeche", "down", -2), ("right jao", "right", 1),
    ("left", "left", 1), ("aage", "right", 1), ("peeche jao", "left", 1), ("click karo", "select", 0),
    ("select", "select", 0), ("isko chala do", "select", 0), ("ok dabao", "select", 0),
    ("pause", "pause", 0), ("ruko", "pause", 0), ("pause karo", "pause", 0), ("play karo", "play", 0),
    ("resume", "play", 0), ("home pe jao", "home", 0), ("go home", "home", 0), ("back", "back", 0),
    ("wapas jao", "back", 0),
    ("suggest a good comedy movie", "chat", 0), ("kuch accha dikhao", "chat", 0), ("what's going on", "chat", 0),
    ("how are you", "chat", 0), ("tell me a joke", "chat", 0), ("kya haal hai", "chat", 0),
    ("are you there", "chat", 0), ("who are you", "chat", 0),
    ("aaj weather kaisa hai", "web_search", 0), ("who won the match yesterday", "web_search", 0),
    ("is {t} good", "web_search", 0),
]
KANS = {2: "do", 3: "teen", 4: "chaar"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--vocab", type=Path, default=REPO / "data" / "collect" / "vocab.toml")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    v = tomllib.loads(a.vocab.read_text())
    rng = random.Random(a.seed)
    seen, out = set(), []
    while len(out) < a.n:
        tpl, action, level = rng.choice(TEMPLATES)
        app = rng.choice(v["apps"])
        t = rng.choice(v["titles"])
        n = rng.choice([10, 15, 20, 25, 30, 40, 50])
        k = rng.choice(list(KANS))
        text = tpl.format(app=app, t=t, n=n, k=rng.choice([str(k), KANS[k]]))
        persona = ""
        if rng.random() < 0.4:  # a character's name in front, as in real use
            persona = rng.choice(list(v["callnames"]))
            text = f"{rng.choice(v['callnames'][persona])}, {text}"
        if text in seen:
            continue
        seen.add(text)
        d = {"action": action, "app": "", "query": "", "level": 0}
        if "{app}" in tpl:
            d["app"] = APP_LABEL.get(app, app)
        if "{t}" in tpl:
            d["query"] = t
        d["level"] = n if level == -1 else k if level == -2 else level
        out.append({"id": f"p{len(out):03d}", "text": text, "persona": persona or "default", **d})
    for r in out:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
