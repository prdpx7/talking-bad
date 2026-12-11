"""Builds a training set for a small "brain" LLM from the big one.

1. Utterances: templates (apps, titles, numbers, Hindi and English verbs) plus free paraphrases
   written by the big model, all in the scope of a TV at home: actions, movies, shows, small talk.
2. Labels: each utterance goes through the live server's Brain (rules, then the big model) with a
   random persona and screen, and the decision is stored.

Output: data/brain/train.jsonl, one {"system", "user", "assistant"} row per line.
Run: cd voice/teacher && uv run distill_brain.py --n 6000   (needs llama-server on :8800)
"""

import argparse
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_server as ls  # noqa: E402

OUT = ls.REPO / "data" / "brain"

# Titles and people for templates come from data/brain/vocab.toml (local); neutral defaults otherwise.
_VOCAB = ls.REPO / "data" / "brain" / "vocab.toml"
_vocab = __import__("tomllib").loads(_VOCAB.read_text()) if _VOCAB.exists() else {}
TITLES = _vocab.get("titles", ["Night Train", "The Long Road", "lofi music", "cricket highlights", "news",
                               "cartoons for kids", "workout music", "stand up comedy", "Blue River", "Space Story"])
APPS = list(ls.APP_NAMES.values())
# (template, action). {t} title, {a} app, {n} number. Gold labels: the big model only writes `say`.
SEARCH = [(x, "search") for x in ["{t} lagao", "{t} chala do", "{t} dhundo", "search {t}", "play {t}", "{t} dikhao",
          "mujhe {t} dekhna hai", "{a} pe {t} lagao", "search {t} on {a}", "{t} on {a}", "{a} mein {t} search karo",
          "put on {t}", "find {t} on {a}", "{t} ka trailer dikhao", "{a} pe {t} dhundo"]]
OPEN = [(x, "open_app") for x in ["{a} khol", "{a} kholo", "open {a}", "{a} chala", "launch {a}", "{a} pe chalo",
        "start {a}", "go to {a}", "{a} khol do bhai"]]
VOLUME = [("awaaz badhao", "volume_up"), ("awaaz kam karo", "volume_down"), ("volume up", "volume_up"),
          ("volume down", "volume_down"), ("thoda loud karo", "volume_up"), ("bahut tez hai", "volume_down"),
          ("volume {n} kar do", "volume_set"), ("set volume to {n}", "volume_set"), ("awaaz {n} pe rakho", "volume_set"),
          ("mute karo", "mute"), ("chup karo", "mute"), ("unmute", "unmute"), ("awaaz wapas lao", "unmute"),
          ("kuch sunai nahi de raha", "volume_up"), ("too loud yaar", "volume_down"), ("volume kam kar", "volume_down")]
NAV = [("click kar", "select"), ("isko chala", "select"), ("select", "select"), ("ok dabao", "select"),
       ("neeche jao", "down"), ("upar jao", "up"), ("aage", "right"), ("peeche", "left"), ("right", "right"),
       ("left", "left"), ("{n} baar right", "right"), ("{n} baar neeche", "down"), ("next wala", "right"),
       ("pichla wala", "left"), ("back jao", "back"), ("wapas jao", "back"), ("home pe chalo", "home"),
       ("ruko", "pause"), ("pause karo", "pause"), ("play karo", "play"), ("resume", "play"),
       ("tv band karo", "power_off"), ("turn off the tv", "power_off"), ("go back", "back"),
       ("full screen kar", "select"), ("skip intro", "select"), ("intro skip karo", "select"), ("ise kholo", "select"),
       ("{n} baar upar", "up"), ("{n} baar left", "left"), ("{n} times down", "down"), ("agle pe jao", "right")]
CHAT = [(x, "chat") for x in ["kya haal hai", "how are you", "tell me a joke", "koi joke sunao", "i am bored",
        "who are you", "what can you do", "thank you", "shukriya", "good night", "kya chal raha hai", "aaj kya dekhu",
        "suggest a movie", "koi acchi comedy batao", "what should we watch tonight", "who is the best actor",
        "tum kaun ho", "mood off hai", "recommend a thriller", "family ke saath kya dekhe", "who directed this movie",
        "is show ke kitne seasons hai", "is this movie good", "make me a sandwich", "order pizza"]]
QUESTIONS = [(x, "web_search") for x in [
    "is {t} good", "{t} ki rating kya hai", "{t} ka cast kaun hai", "who is in {t}", "{t} kab release hui",
    "{t} ka next season kab aayega", "is {t} on netflix", "{t} kis baare mein hai", "how long is {t}",
    "aaj ka cricket score", "india ka match kisne jeeta", "aaj ki news kya hai", "weather kaisa hai aaj",
    "kal baarish hogi kya", "latest bollywood news", "who won the ipl", "{c} ki nayi movie konsi hai",
    "how old is {c}", "{c} ki wife kaun hai", "what is {c} doing these days", "oscar kisne jeeta",
    "petrol ka price kya hai", "aaj kaun sa din hai", "sensex kitna hai"]]
CELEBS = _vocab.get("people", ["a famous actor", "the cricket captain", "the director"])
NUM = {"ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "chhe": 6, "saat": 7, "aath": 8, "nau": 9,
       "das": 10, "pandrah": 15, "bees": 20, "pachees": 25, "tees": 30, "paintees": 35, "chalees": 40, "pachas": 50,
       "saath": 60, "sattar": 70, "assi": 80, "sau": 100, "two": 2, "three": 3, "five": 5, "ten": 10, "twenty": 20,
       "thirty": 30, "fifty": 50, **{str(k): k for k in (1, 2, 3, 4, 5, 8, 10, 12, 15, 18, 20, 22, 24, 25, 26, 30,
                                                           35, 40, 45, 50, 60, 75, 80, 100)}}
HOME = [("lights on karo", "lights_on"), ("light jala do", "lights_on"), ("turn on the lights", "lights_on"),
        ("{r} ki light on karo", "lights_on"), ("lights off", "lights_off"), ("light band karo", "lights_off"),
        ("{r} ki light bujha do", "lights_off"), ("light {n} percent pe kar", "lights_set"),
        ("dim the lights", "lights_set"), ("light thodi kam karo", "lights_set"),
        ("ac on karo", "ac_on"), ("ac chala do", "ac_on"), ("ac band karo", "ac_off"), ("turn off the ac", "ac_off"),
        ("ac {n} pe kar do", "ac_set"), ("set ac to {n} degrees", "ac_set"), ("temperature {n} karo", "ac_set"),
        ("pankha chala do", "fan_on"), ("fan on karo", "fan_on"), ("fan band karo", "fan_off"),
        ("pankha band kar", "fan_off"), ("fan speed {n} kar", "fan_set"), ("pankha {n} pe kar", "fan_set"),
        ("{n} minute ka timer lagao", "timer_set"), ("set a timer for {n} minutes", "timer_set"),
        ("{n} minute baad yaad dilana {q}", "timer_set"), ("remind me in {n} minutes to {q}", "timer_set"),
        ("brightness {n} kar do", "brightness_set"), ("yaar light band kar", "brightness_down"),
        ("light kam kar", "brightness_down"), ("yaar roshni kam kar", "brightness_down"),
        ("roshni thodi kam karo", "brightness_down"), ("roshni badhao", "brightness_up"),
        ("thodi roshni badha do", "brightness_up"), ("tv bahut chamak raha", "brightness_down"),
        ("decrease the brightness", "brightness_down"), ("screen dim karo", "brightness_down"),
        ("thoda bright karo", "brightness_up"), ("increase the brightness", "brightness_up"),
        ("tv bahut dark hai", "brightness_up"), ("screen thodi bright karo", "brightness_set"),
        ("set brightness to {n}", "brightness_set"), ("cinema mode lagao", "picture_mode"),
        ("picture mode game kar", "picture_mode"), ("vivid mode on karo", "picture_mode")]
HOME += [("mere pi ki disk space bata", "pi_status"), ("pi ka disk kitna bhara hai", "pi_status"),
         ("how much space is left on the pi", "pi_status"), ("pi theek chal raha hai kya", "pi_status"),
         ("raspberry pi ka status bata", "pi_status"), ("ek baar herdr session khol", "herdr_open"),
         ("herdr session open kar", "herdr_open"), ("pi pe herdr khol", "herdr_open"),
         ("open the herdr session", "herdr_open"), ("ek baar claude start kar", "claude_start"),
         ("claude start karna", "claude_start"), ("start claude on the pi", "claude_start"),
         ("herdr mein claude chala do", "claude_start")]
HOME += [("download {t}", "request_movie"), ("{t} download kar do", "request_movie"),
         ("download {t} using starfish", "request_movie"), ("starfish pe {t} request karo", "request_movie"),
         ("{t} library mein daal do", "request_movie"), ("request {t}", "request_movie"),
         ("mujhe {t} chahiye library mein", "request_movie")]
ROOMS = ["bedroom", "living room", "kitchen", "hall", "balcony"]
TASKS = ["take medicine", "call mom", "check the oven", "drink water", "turn off the geyser", "pick up the kids"]
# Whisper's usual mishears of Hinglish words (applied to some template commands; the label stays the same).
MISHEAR = {"kam": ["come", "calm"], "kar": ["car", "core"], "karo": ["caro", "carlo"], "khol": ["cool", "coal"],
           "kholo": ["cool oh", "colo"], "awaaz": ["avaz", "aawaz"], "neeche": ["niche", "nichey"],
           "chala": ["chalo", "challa"], "lagao": ["lagau", "la gao"], "hotstar": ["hot star", "hot sir"],
           "badhao": ["badao", "bada o"], "pankha": ["punkha", "panka"], "band": ["bund", "bend"],
           "baar": ["bar", "bhar"], "herdr": ["harder", "herder", "hardware"], "claude": ["cloud", "clod"], "starfish": ["star fish", "starfis"], "dhundo": ["dhoondo", "dundo"], "click": ["clique", "clicker"]}


# Persona names and their sound-alikes come from local config (data/brain/vocab.toml: name_mishears).
MISHEAR.update(_vocab.get("name_mishears", {}))


def mishear(rng: random.Random, text: str) -> str:
    words = text.split()
    for i, w in enumerate(words):
        if w.lower().strip(",") in MISHEAR and rng.random() < 0.6:
            words[i] = rng.choice(MISHEAR[w.lower().strip(",")])
    return " ".join(words)


KINDS: dict = {}  # set by --only
PREFIX = ["", "", "", "bhai ", "yaar ", "oye ", "please ", "jaldi ", "{p}, ", "{p} "]


def templated(rng: random.Random, personas: list[str]) -> tuple[str, dict]:
    kinds = KINDS or {"search": 24, "open": 12, "volume": 14, "nav": 18, "chat": 12, "question": 8, "home": 14}
    kind = rng.choices(list(kinds), list(kinds.values()))[0]
    t, action = rng.choice({"search": SEARCH, "open": OPEN, "volume": VOLUME, "nav": NAV, "chat": CHAT,
                            "question": QUESTIONS, "home": HOME}[kind])
    title, app = rng.choice(TITLES), rng.choice(APPS)
    ranges = {"volume_set": (5, 100), "lights_set": (5, 100), "brightness_set": (5, 100), "ac_set": (16, 30),
              "fan_set": (1, 5), "timer_set": (1, 60)}
    lo, hi = ranges.get(action, (1, 10))
    n = rng.choice([k for k in NUM if lo <= NUM[k] <= hi]) if "{n}" in t else "2"
    room, task = rng.choice(ROOMS), rng.choice(TASKS)
    s = t.format(t=title, a=app, n=n, c=rng.choice(CELEBS), r=room, q=task)
    gold = {"action": action}
    if action == "search":
        gold.update(query=title, app=app if "{a}" in t else None)
    elif action == "open_app":
        gold.update(app=app)
    elif "{n}" in t:
        gold.update(level=NUM[n])
    elif action in ("select", "up", "down", "left", "right"):
        gold.update(level=1)
    if "{r}" in t:
        gold.update(app=room)
    if action == "request_movie":
        gold.update(query=title)
    if action == "timer_set" and "{q}" in t:
        gold.update(query=task)
    if action == "picture_mode":
        gold.update(query=next(m for m in ("cinema", "game", "vivid", "standard") if m in t))
    if action in ("lights_set", "brightness_set") and "{n}" not in t:
        gold.update(level=None)  # "dim the lights": any level is fine
    text = (rng.choice(PREFIX).format(p=rng.choice(personas)) + s).strip()
    if kind != "chat" and rng.random() < 0.25:
        text = mishear(rng, text)
    return text, gold


TOPICS = ["changing the volume", "opening an app on the TV", "searching for a movie or show",
          "moving around the TV menu", "pausing or playing", "asking the TV for a movie suggestion",
          "chatting casually with the TV", "asking a question about a movie or actor",
          "asking about cricket, news or weather today", "turning the TV off"]


def chat(llm: str, prompt: str, temperature: float = 1.0) -> str:
    body = {"model": "brain", "messages": [{"role": "user", "content": prompt}], "temperature": temperature,
            "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{llm}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def paraphrases(llm: str, rng: random.Random) -> list[str]:
    topic = rng.choice(TOPICS)
    text = chat(llm, f"Write 15 short, different things an Indian person would really say out loud to their "
                     f"smart TV about {topic}. Plain everyday words: simple Hindi or English or Hinglish, in Latin "
                     f"letters, like 'awaaz thodi kam kar' or 'Netflix pe kuch accha lagao'. Clear requests, not "
                     f"poetry. 2 to 9 words each. One per line, no numbering, no quotes.")
    lines = [re.sub(r"^[\s\-\d.)*]+", "", x).strip().strip('"') for x in text.splitlines()]
    return [x for x in lines if 2 <= len(x.split()) <= 12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--llm", default="http://127.0.0.1:8800/v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="comma list of template kinds, e.g. question")
    ap.add_argument("--out", default="train.jsonl")
    ap.add_argument("--topics", default="", help="'|' separated paraphrase topics, replacing the defaults")
    args = ap.parse_args()
    if args.only:
        KINDS.update({k: 1 for k in args.only.split(",")})
    if args.topics:
        TOPICS[:] = args.topics.split("|")
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = ls.load_personas()
    pids = list(cfg["persona"])
    names = [cfg["persona"][p]["names"][0].title() for p in pids]
    rng = random.Random(7)

    utts = dict(templated(rng, names) for _ in range(args.n * 2 // 3))  # text -> gold label
    with ThreadPoolExecutor(args.workers) as pool:
        for batch in pool.map(lambda i: paraphrases(args.llm, random.Random(i)), range(args.n // 3 // 12)):
            utts.update({u: None for u in batch if u not in utts})
    utts = sorted(utts.items())
    rng.shuffle(utts)
    print(f"{len(utts)} utterances", flush=True)

    screens = ["home screen"] + APPS[:8]

    def label(i_u):
        i, (u, gold) = i_u
        r = random.Random(i)
        brain = ls.Brain(cfg, args.llm)  # fresh: no history, no sticky persona
        brain.default = r.choice(pids)
        state = {"screen": r.choice(screens), "volume": r.choice([5, 15, 20, 30, 45])}
        pid, text = brain.pick_persona(u)
        # Random tool list: the TV tools, often some home groups, in random order. The group the gold action
        # needs is always there, except in some rows that teach "not in the list -> say you can't".
        home = [g for g in ls.TOOLS if g not in ls.TV_TOOLS]
        tools = ls.TV_TOOLS + r.sample(home, r.choice([0, 0, 1, 2, 3, len(home)]))
        need = next((g for g, (acts, _) in ls.TOOLS.items() if gold and gold["action"] in acts), None)
        missing = False
        if need and need not in tools:
            tools.append(need)
        if need and need not in ("apps", "search", "web") and r.random() < 0.12:
            tools.remove(need)
            missing = True
        r.shuffle(tools)
        brain.tools = tools
        system = brain.prompt(pid, APPS, state)  # before decide(): afterwards its recap holds the answer
        try:
            d = brain.decide(pid, text, APPS, state)
        except Exception:  # noqa: BLE001
            return None
        if missing:  # the needed tool is not on the list: a short in-character "can't do that yet"
            say = r.choice(cfg["persona"][pid]["lines"]["unknown"])
            d = {"action": "chat", "app": "", "level": 0, "query": "", "say": say}
            gold = None
        if gold:  # templates know the right action: keep the big model's reply only
            level = gold.get("level", 0)
            if level is None:  # any level the big model chose ("dim the lights")
                level = d.get("level") if d.get("action") == gold["action"] and d.get("level") else 30
            fixed = {"action": gold["action"], "app": gold.get("app") or "", "level": level,
                     "query": gold.get("query", "")}
            if gold["action"] == "web_search":
                fixed["query"] = d.get("query") if d.get("action") == "web_search" and d.get("query") else text
            if gold["action"] == "search" and not gold.get("app"):
                fixed["app"] = d.get("app", "") if d.get("action") == "search" else ""
            if d["action"] != gold["action"] and gold["action"] == "chat":
                return None  # no reply to reuse for a chat the big model misread
            if d["action"] != gold["action"]:
                lines = cfg["persona"][pid].get("lines", {})
                key = "nav" if gold["action"] in ("select", "up", "down", "left", "right") else gold["action"]
                d["say"] = r.choice(lines.get(key, ["Done."])).format(app=fixed["app"] or "it", level=fixed["level"],
                                                                       query=fixed["query"] or "that")
            d.update(fixed)
        return {"system": system, "user": text, "persona": pid, "utterance": u, "gold": bool(gold), "tools": tools,
                "assistant": json.dumps({k: d.get(k, "" if k != "level" else 0)
                                         for k in ("action", "app", "level", "query", "say")}, ensure_ascii=False)}

    done = 0
    with open(OUT / args.out, "w") as f, ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(label, enumerate(utts)):
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done += 1
                if done % 200 == 0:
                    print(f"labelled {done}/{len(utts)}", flush=True)
    print(f"wrote {done} rows to {OUT / args.out}")


if __name__ == "__main__":
    main()
