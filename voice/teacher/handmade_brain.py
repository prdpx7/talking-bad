"""Hand-written brain training rows for what live TV tests got wrong (2026-12-12):

- titles in a named app, Hindi phrasing ("TITLE Prime pe lagao") -> search in that app;
- no app named while an app with search is on screen -> search in the screen's app;
- an app ruled out ("not on YouTube") -> the other app if named, else ask which app;
- chat (greetings, how are you, thanks, who are you, bored, jokes) -> a short in-character reply, never an action;
- "suggest a comedy" -> a chat suggestion, never a search for a title the user did not say.

Titles come from data/brain/vocab.toml (hindi_titles, titles, comedy_picks) and the replies from
data/brain/handmade.toml, both local. Labels are written here, not by a teacher model.

Run: cd voice/teacher && uv run handmade_brain.py  -> data/brain/train-v5.jsonl
Then: uv run build_brain_set.py --compact --out train-compact.jsonl train-all.jsonl ... train-v5.jsonl
"""

import json
import random
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from brain import TOOLS, TV_TOOLS, load_personas  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "brain"

APP_SPOKEN = {"Prime Video": ["Prime", "Prime Video", "Amazon Prime"], "Netflix": ["Netflix"],
              "JioHotstar": ["Hotstar", "JioHotstar", "Jio Hotstar"], "Sony LIV": ["Sony LIV", "SonyLIV"],
              "YouTube": ["YouTube"]}
SEARCH_APPS = ["Prime Video", "Netflix", "JioHotstar", "Sony LIV"]  # apps with a search link (brain.SEARCH_LINKS)

IN_APP = ["{t} {a} pe lagao", "{a} pe {t} chalao", "play {t} on {a}", "{a} mein {t} dikhao", "{t} dekhna hai {a} pe",
          "{a} kholke {t} search karo", "put on {t} in {a}", "{t} {a} pe laga do", "{a} pe {t} play karo",
          "search {t} on {a}", "{a} par {t} chala do yaar", "open {a} and play {t}", "{t} on {a}"]
NO_APP = ["{t} lagao", "{t} chala do", "play {t}", "mujhe {t} dekhna hai", "{t} dikhao", "{t} search karo",
          "put on {t}", "{t} play karo", "search {t}"]
NOT_APP = ["{g} dikhao but not on {x}", "{x} pe nahi yaar", "not on {x} bro", "{x} mat kholo", "{g} chahiye, {x} pe nahi",
           "I want to watch a {g} but not on {x}", "no not {x}", "{x} nahi, kuch aur"]
NOT_APP_OTHER = ["{x} pe nahi, {a} pe {t} lagao", "not {x}, play {t} on {a}", "{x} mat kholo, {a} pe {t} chalao",
                 "{t} lagao but on {a}, not {x}"]
CHAT = {
    "greet": ["yo", "hey", "hello", "what's up", "whats up", "yo what's going on", "kya haal hai", "kaise ho", "sup",
              "hi there", "namaste", "hey whats up man", "kya chal raha hai"],
    "how": ["how are you", "kaise ho tum", "how's it going", "aap kaise ho", "how are you doing today"],
    "thanks": ["thanks", "thank you", "shukriya", "dhanyavaad", "thanks man", "great thanks"],
    "who": ["who are you", "tum kaun ho", "what's your name", "tumhara naam kya hai", "who is this"],
    "bored": ["I'm bored", "bore ho raha hoon", "kuch maza nahi aa raha", "I am so bored"],
    "joke": ["tell me a joke", "joke sunao", "kuch funny bolo", "make me laugh"],
}
SUGGEST = ["koi achhi comedy movie batao", "suggest a comedy movie", "I want to watch a comedy movie",
           "kuch funny dikhao", "comedy movie dekhni hai", "recommend something funny", "koi comedy batao yaar"]
GENRES = ["comedy movie", "horror movie", "action movie", "thriller", "romantic movie"]
CITIES = ["Mumbai", "Bangalore", "Pune", "Jaipur", "Kolkata", "Chennai", "Hyderabad", "Lucknow"]
WEB = [("{c} weather", "{c} mein mausam kaisa hai"), ("{c} weather", "weather in {c}"),
       ("{c} weather", "{c} ka temperature kitna hai"), ("weather tomorrow", "kal mausam kaisa rahega"),
       ("is it raining", "bahar baarish ho rahi hai kya"), ("cricket score", "match ka score batao"),
       ("cricket score", "what's the cricket score"), ("cricket score", "score kitna hua"),
       ("who won the match today", "aaj match kaun jeeta"), ("who won the match today", "who won today's match"),
       ("India match result", "india jeeta ya haara"), ("news today", "aaj ki khabar kya hai")]
OPEN_APPS = ["Play Store", "YouTube", "Netflix", "Prime Video", "JioHotstar", "Sony LIV", "YouTube Music",
             "MX Player", "Jellyfin"]
OPEN = ["{a} kholo", "{a} open karo", "open {a}", "{a} chalu karo", "launch {a}", "{a} khol do yaar", "go to {a}"]
VOLUME = [("volume_up", "increase the volume"), ("volume_up", "turn the volume up"), ("volume_up", "louder please"),
          ("volume_up", "awaaz badhao"), ("volume_up", "kuch sunai nahi de raha"), ("volume_up", "turn it up"),
          ("volume_down", "decrease the volume"), ("volume_down", "too loud"), ("volume_down", "awaaz kam karo"),
          ("volume_down", "TV bahut shor kar raha hai"), ("volume_down", "bahut zor se baj raha hai"),
          ("volume_down", "turn it down"), ("unmute", "unmute the TV"), ("unmute", "sound wapas chalu karo"),
          ("unmute", "awaaz chalu karo")]
SCREENS = ["home screen", "YouTube", "Netflix", "Prime Video", "JioHotstar"]


def main():
    cfg = load_personas()
    vocab = tomllib.load(open(DATA / "vocab.toml", "rb"))
    lines = tomllib.load(open(DATA / "handmade.toml", "rb"))
    titles = vocab.get("hindi_titles", []) + vocab.get("titles", [])
    picks = vocab.get("comedy_picks", ["a classic comedy"])
    rng = random.Random(5)
    personas = [p for p in cfg["persona"] if p in lines]
    home = [g for g in TOOLS if g not in TV_TOOLS]
    rows = []

    def add(text: str, pid: str, named: bool, screen: str, answer: dict):
        # The server strips the persona's name before the brain sees the text (Brain.pick_persona), so rows
        # carry no names; the persona only changes the prompt and the reply's voice.
        text = rng.choice([text, text.lower(), text.capitalize()])
        tools = TV_TOOLS + rng.sample(home, rng.choice([0, 1, 2, len(home)]))
        rng.shuffle(tools)
        answer = {"action": "chat", "app": "", "level": 0, "query": "", "say": "", **answer}
        rows.append({"system": f"On screen now: {screen}. Volume: {rng.choice([10, 20, 35, 50])}.", "user": text,
                     "persona": pid, "utterance": text, "gold": True, "tools": tools,
                     "assistant": json.dumps(answer, ensure_ascii=False)})

    def persona():
        pid = rng.choice(personas)
        return pid, pid != cfg.get("default") or rng.random() < 0.4

    for _ in range(700):  # a title in a named app
        pid, named = persona()
        app = rng.choice(SEARCH_APPS + ["YouTube"])
        t = rng.choice(titles)
        add(rng.choice(IN_APP).format(t=t, a=rng.choice(APP_SPOKEN[app])), pid, named, rng.choice(SCREENS),
            {"action": "search", "app": app, "query": t})
    for _ in range(300):  # no app named: the app on screen if it can search, else empty (YouTube)
        pid, named = persona()
        screen = rng.choice(SCREENS)
        t = rng.choice(titles)
        app = screen if screen in SEARCH_APPS else ""
        add(rng.choice(NO_APP).format(t=t), pid, named, screen, {"action": "search", "app": app, "query": t})
    for _ in range(150):  # an app ruled out, none named instead: ask which app
        pid, named = persona()
        add(rng.choice(NOT_APP).format(g=rng.choice(GENRES), x="YouTube"), pid, named, rng.choice(SCREENS),
            {"say": rng.choice(lines[pid]["which_app"])})
    for _ in range(150):  # an app ruled out, another named: that one
        pid, named = persona()
        app = rng.choice(SEARCH_APPS)
        t = rng.choice(titles)
        add(rng.choice(NOT_APP_OTHER).format(x="YouTube", a=rng.choice(APP_SPOKEN[app]), t=t), pid, named,
            rng.choice(SCREENS), {"action": "search", "app": app, "query": t})
    for kind, utterances in CHAT.items():  # chat: never an action
        for _ in range(60):
            pid, named = persona()
            add(rng.choice(utterances), pid, named, rng.choice(SCREENS), {"say": rng.choice(lines[pid][kind])})
    for _ in range(150):  # suggestions are chat, not a search for a title the user never said
        pid, named = persona()
        t = rng.choice(picks)
        add(rng.choice(SUGGEST), pid, named, rng.choice(SCREENS),
            {"say": rng.choice(lines[pid]["suggest"]).format(title=t)})

    # Counter-weights (v5b): the first v5 run got worse at web questions, opening apps and plain volume
    # commands, so these keep the old behaviour. Replies are reused from the older set, per persona.
    says = {}
    for line in open(DATA / "train-all.jsonl"):
        r = json.loads(line)
        a = json.loads(r["assistant"])
        if a.get("say") and a.get("action") in ("web_search", "open_app", "volume_up", "volume_down", "unmute"):
            says.setdefault((r.get("persona"), a["action"]), []).append(a["say"])

    def say(pid: str, action: str) -> str:
        pool = says.get((pid, action)) or [s for (p, a), v in says.items() if a == action for s in v]
        return rng.choice(pool) if pool else ""

    noise = ["", "", "", "so ", "he saw ", "hey ", "okay ", "yaar "]  # leftovers when a name is misheard
    for _ in range(200):
        pid, named = persona()
        q, text = rng.choice(WEB)
        city = rng.choice(CITIES)
        add(rng.choice(noise) + text.format(c=city), pid, named, rng.choice(SCREENS),
            {"action": "web_search", "query": q.format(c=city), "say": say(pid, "web_search")})
    for _ in range(200):
        pid, named = persona()
        app = rng.choice(OPEN_APPS)
        add(rng.choice(noise) + rng.choice(OPEN).format(a=app), pid, named, rng.choice(SCREENS),
            {"action": "open_app", "app": app, "say": say(pid, "open_app")})
    for _ in range(240):
        pid, named = persona()
        action, text = rng.choice(VOLUME)
        add(rng.choice(noise) + text, pid, named, rng.choice(SCREENS), {"action": action, "say": say(pid, action)})

    out = DATA / "train-v5.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = {}
    for r in rows:
        a = json.loads(r["assistant"])["action"]
        kinds[a] = kinds.get(a, 0) + 1
    print(f"wrote {len(rows)} rows to {out}: {kinds}")


if __name__ == "__main__":
    main()
