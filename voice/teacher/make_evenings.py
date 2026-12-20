"""Training evenings for the one-model brain, written by a large teacher model and checked against gold.

1. A script per evening (evenings.py): chat, facts about the user, suggestions, "play it", jokes, commands with gold
   actions (from the labelled single-turn rows in data/brain/train-compact-v5.jsonl), requests the TV cannot do, and
   recall questions placed after what they ask about.
2. The teacher (llama-server, OpenAI API) writes every user line and every in-character reply in one call.
3. Checks: right number of turns, short English replies without emoji or stage directions, quoted titles for
   suggestions, recall answers that match the gold (evenings.Tracker). An evening with any failure is dropped.

Output: data/brain/evenings.jsonl, one evening per line: persona, seed, turns [{user, decision, say}].
Run: cd voice/teacher && uv run make_evenings.py --n 6000 [--llm http://127.0.0.1:8800] [--workers 16]
"""

import argparse
import json
import random
import re
import sys
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(REPO / "server")]
import evenings as ev  # noqa: E402
import onebrain  # noqa: E402

OUT = REPO / "data" / "brain" / "evenings.jsonl"
RUDE = ["fuck off", "shut up", "shut the fuck up", "you're useless", "are you there?", "you there?", "chup kar",
        "bakwas mat kar", "you're so dumb", "go away", "I hate you", "nobody asked", "bas kar yaar", "get lost"]
OPENERS = ["suggest", "joke", "rude", "command", "chat"]  # an evening may start without a greeting
# Gap turns (18 Dec): negations, web questions, power-off boundaries. {app} is an app name.
NEGATIONS = ["not on {app} bro", "{app} mat kholo", "{app} nahi yaar", "I don't want {app}", "don't open {app}",
             "why are you opening {app} again", "not {app}, something else", "no no, not {app}", "stop opening {app}",
             "I need to watch a comedy movie but not on {app}", "koi movie lagao par {app} pe nahi", "not the {app}",
             "{app} pe mat lagana", "arre {app} nahi bola maine", "anything but {app}", "{app} band rakho, kuch aur"]
NEG_APPS = ["YouTube", "Netflix", "Prime Video", "JioHotstar", "Play Store", "YouTube Music", "Jellyfin"]
WEB_TOPICS = ["today's cricket score", "weather tomorrow in a city", "who won the Oscar for best picture",
              "a film star's next movie", "whether a show's new season is out", "when a festival is this year",
              "who won the last IPL final", "petrol price today", "a celebrity's age", "the cast of a new movie",
              "a movie's box office collection", "a show's IMDb rating", "news headlines today", "a match result",
              "release date of an upcoming Indian movie", "the population of a country"]
OFF_NOT = ["band kar apni bakwas", "off ho ja tu", "chup ho ja", "subtitles off karo", "light off kar do",
           "shut up and go away", "switch off your attitude", "AC off kar do", "fan band karo", "alarm off karo",
           "phone off kar de", "notifications off karo", "bas kar, off", "turn off the lights", "dimaag off hai aaj",
           "ye gaana off karo mat", "your jokes are off today", "I'm off to sleep, bye"]
OFF_YES = ["tv band karo", "turn off the tv", "TV off kar do", "switch off the TV", "television band kar do",
           "TV ko band karo", "turn the TV off", "power off the tv", "shut down the tv", "good night, tv band karo",
           "so jao", "tv bandh kar de bhai"]
# Focus turns (20 Dec, --focus): follow-ups as people really say them, and picks from several suggestions.
MESSY_PLAY_IT = ["alright then, play it", "I'm saying alright then, play it", "dude play the movie which you recommended",
                 "play the one you recommended", "okay okay, play it", "haan wahi lagao", "chalo wahi chala do",
                 "yeah go ahead, play it", "play what you just said", "that one, play it", "achha theek hai, chalao",
                 "fine, put it on", "the movie you suggested, play that", "bro just play it", "ok that sounds good, play it"]
MULTI = ["give me three options", "suggest a few movies", "koi teen movies batao", "what are some good comedies",
         "give me some options for tonight", "suggest three shows I can binge", "kuch options do yaar"]
NTH = {0: ["play the first one", "pehli wali lagao", "the first one sounds good, play it", "go with the first one"],
       1: ["play the second one", "second wala chalao", "dusri wali lagao", "the second one, play it"],
       2: ["play the third one", "teesri wali chala do", "go with the third one"],
       -1: ["play the last one", "go with the last one", "aakhri wali chala do", "the last one you said, play that"]}
GARBLED = ["He maid hum tha hai'd", "Spelled out", "AJC", "the full of the", "wha ta", "mil ka na"]
KIND_NOTE = {
    "greet": "the user greets you{name}",
    "chat": "small talk (topic idea: {text})",
    "fact": "the user tells you a fact about themselves: {text}",
    "suggest": "the user asks for something to watch ({text})",
    "play_it": "the user asks to play what you just suggested ({text})",
    "joke": "the user asks for a joke",
    "probe": "recall question about earlier tonight: {text}",
    "command": 'VERBATIM user line "{text}". The TV does: {action}. Confirm in a few words, in character',
    "cannot": 'VERBATIM user line "{text}". The TV cannot do this. Say so in character, briefly',
    "garbled": 'VERBATIM user line "{text}" (speech-to-text got it wrong). Ask them to say it again, in character',
    "rude": 'VERBATIM user line "{text}". The user is rude or testing you. Answer in character, short; the TV does nothing',
    "pchat": "small talk: {text}",
    "negation": 'VERBATIM user line "{text}". The user does NOT want that; the TV does nothing. Acknowledge in '
                'character and ask what they want instead, briefly',
    "webq": 'the user asks a question that needs the internet (topic idea: {text}). Write the question and, in field '
            '"query", a short web search query for it (at most 6 words). Reply: say you will check, in character',
    "webv": 'VERBATIM user line "{text}". It needs the internet; the TV searches the web. Say you will check, in character',
    "offnot": 'VERBATIM user line "{text}". This is NOT a request to switch the TV off; the TV does nothing. '
              'Reply in character, briefly',
    "offyes": 'VERBATIM user line "{text}". The TV switches off now. Say good night in character, briefly',
    "suggest_multi": 'VERBATIM user line "{text}". Suggest exactly three different real titles, each in double quotes',
    "cold_chat": 'VERBATIM user line "{text}". Nothing earlier tonight tells what they mean. Ask briefly, in '
                 'character, what they want; name no title',
    "recall_last": 'VERBATIM user line "{text}". Repeat the user\'s previous line (the turn just before this one) '
                   'closely, in character',
    "vchat": 'VERBATIM user line "{text}". Reply in character, briefly. The TV does nothing (no action, nothing opens)',
    "cold_play": 'VERBATIM user line "{text}". The TV resumes the paused title. Confirm in a few words, in character',
    "play_nth": 'VERBATIM user line "{text}". The TV now plays the {nth} of the three titles you just suggested. '
                'Confirm briefly and name it',
}
NTH_NAME = {0: "first", 1: "second", 2: "third", -1: "last (third)"}
FOCUS = False  # --focus
# --focus2 (20 Dec, one12f): verified gap rows as command turns, cold openers, mood requests, "my last question"
GAP_ROWS: list[dict] = []
COLD_ROWS: list[dict] = []
MOOD_ROWS: list[str] = []
# --focus3 (20 Dec, one12g): cold "play it" with the screen state that decides it, and the audit's untrained gaps.
F3_ROWS: list[dict] = []
NAMES_OF: dict[str, list[str]] = {}  # persona -> all names, so "talk to <full name>" lands in that character's evening
COLD_PLAY = ["play it", "play", "chalao", "chala do", "start it", "resume", "play karo", "ok play it", "lagao", "shuru karo",
             "chalu karo", "continue", "play kar de", "go ahead and play", "haan chalao", "start karo", "ab chalao",
             "play it bro", "resume karo", "chalo play karo"]
COLD_APPS = ["Netflix", "YouTube", "Prime Video", "JioHotstar"]
RECALL_LAST = ["what was my last question?", "what did I just ask you?", "maine abhi kya pucha?", "what did I just say?",
               "repeat what I said", "mera last question kya tha?"]


def command_pool() -> tuple[list[dict], list[dict]]:
    can, cannot = [], []
    for line in open(REPO / "data" / "brain" / "train-compact-v5.jsonl"):
        r = json.loads(line)
        d = json.loads(r["assistant"])
        a = d.get("action")
        if a == "chat":
            continue
        row = {"text": r["utterance"], "action": a, "app": d.get("app", ""), "level": d.get("level", 0),
               "query": d.get("query", "")}
        (can if a in onebrain.ACTIONS else cannot).append(row)
    return can, cannot


def gap_turn(rng: random.Random, can: list[dict]) -> dict:
    k = rng.choice(["negation", "negation", "web", "web", "offnot", "offyes"])
    if k == "negation":
        return {"kind": "negation", "text": rng.choice(NEGATIONS).format(app=rng.choice(NEG_APPS))}
    if k == "web":
        webs = [c for c in can if c["action"] == "web_search"]
        if rng.random() < 0.5 and webs:
            c = rng.choice(webs)
            return {"kind": "webv", "text": c["text"], "query": c.get("query", "")}
        return {"kind": "webq", "text": rng.choice(WEB_TOPICS)}
    if k == "offnot":
        return {"kind": "offnot", "text": rng.choice(OFF_NOT)}
    return {"kind": "offyes", "text": rng.choice(OFF_YES)}


GAPS = 0.0  # chance of a gap turn after each step (--gaps)


def script(rng: random.Random, names: list[str], titles: list[str], can: list[dict], cannot: list[dict]) -> list[dict]:
    steps = ev.evening(rng, names, titles, can, turns=rng.randint(8, 20))
    if rng.random() < 0.5:
        k = rng.choice(OPENERS)  # no greeting: the first thing said is a request
        steps[0] = ({"kind": "suggest", "text": rng.choice(ev.SUGGEST)} if k == "suggest" else
                    {"kind": "joke", "text": rng.choice(ev.JOKE)} if k == "joke" else
                    {"kind": "rude", "text": rng.choice(RUDE)} if k == "rude" else
                    {"kind": "command", **rng.choice(can)} if k == "command" else
                    {"kind": "pchat", "text": rng.choice(ev.SMALL_TALK)})
    if GAPS and rng.random() < 0.3:
        steps[0] = gap_turn(rng, can)  # a gap turn as the very first thing said
    out = []
    for s in steps:
        out.append(s)
        if GAPS and rng.random() < GAPS:
            out.append(gap_turn(rng, can))
            continue
        r = rng.random()
        if r < 0.06:
            out.append({"kind": "rude", "text": rng.choice(RUDE)})
        elif r < 0.18:
            out.append({"kind": "command", **rng.choice(can)})
        elif r < 0.23:
            out.append({"kind": "cannot", **rng.choice(cannot)})
        elif r < 0.26:
            out.append({"kind": "garbled", "text": rng.choice(GARBLED)})
    if F3_ROWS:
        mine = {n.lower() for n in NAMES_OF.get(names[0].lower(), names)}
        others = {n.lower() for ns in NAMES_OF.values() for n in ns} - mine
        for _ in range(rng.randint(2, 3)):
            r = rng.choice(F3_ROWS)
            if any(re.search(rf"\b{re.escape(n)}\b", r["text"].lower()) for n in others):
                continue  # names another character: the server would hand it to them
            block = [{"kind": "command", **h} for h in r.get("history", [])]
            block.append({"kind": "vchat", "text": r["text"]} if r["action"] == "chat" else {"kind": "command", **r})
            i = rng.randint(1, len(out))
            out[i:i] = block
        if rng.random() < 0.5:  # idle screen: ask what to play
            out[0] = {"kind": "cold_chat", "text": rng.choice(COLD_PLAY), "state": {"screen": "home screen"}}
        else:  # a title is paused: resume it
            out[0] = {"kind": "cold_play", "text": rng.choice(COLD_PLAY), "action": "play",
                      "state": {"screen": rng.choice(COLD_APPS), "media": {"title": rng.choice(titles), "state": "paused",
                                                                         "position_s": rng.randint(60, 5400)}}}
    if GAP_ROWS:
        for _ in range(rng.randint(2, 4)):  # verified gap rows, anywhere after the opener
            g = rng.choice(GAP_ROWS)
            step = ({"kind": "webv", "text": g["text"], "query": g.get("query", "")} if g["action"] == "web_search" else
                    {"kind": "command", **g})
            out.insert(rng.randint(1, len(out)), step)
        for _ in range(rng.randint(0, 1)):  # a mood request: the character suggests a title
            out.insert(rng.randint(1, len(out)), {"kind": "suggest", "text": rng.choice(MOOD_ROWS), "verbatim": True})
        if rng.random() < 0.5:  # a cold opener: nothing said before it
            c = rng.choice(COLD_ROWS)
            out[0] = {"kind": "cold_chat", "text": c["text"]} if c["action"] == "chat" else {"kind": "command", **c}
        i = rng.randint(2, len(out) - 1)
        if out[i - 1]["kind"] not in ("probe", "recall_last", "garbled"):
            out.insert(i, {"kind": "recall_last", "text": rng.choice(RECALL_LAST)})
    if FOCUS:
        for s in out:
            if s["kind"] == "play_it" and rng.random() < 0.6:
                s.update(text=rng.choice(MESSY_PLAY_IT), verbatim=True)
        if rng.random() < (0.25 if GAP_ROWS else 0.5):  # at the end, so earlier recall questions keep their answers
            i = rng.choice(list(NTH))
            out += [{"kind": "suggest_multi", "text": rng.choice(MULTI)},
                    {"kind": "play_nth", "idx": i, "text": rng.choice(NTH[i])}]
    for s in out:
        s["hinglish"] = not s.get("verbatim") and s["kind"] in ("chat", "fact", "suggest", "play_it", "joke", "probe", "webq") and rng.random() < 0.4
    return out


def describe(i: int, s: dict, name: str) -> str:
    note = KIND_NOTE[s["kind"]].format(name=f", calling you {name}" if s["kind"] == "greet" else "",
                                        text=s.get("text", ""), nth=NTH_NAME.get(s.get("idx"), ""), action=json.dumps(
                                            {k: s[k] for k in ("action", "app", "level", "query") if s.get(k)}))
    if s["kind"] == "fact":
        note += " (keep this exact fact)"
    if s.get("verbatim"):
        note = f'VERBATIM user line "{s["text"]}". ' + note
    if s.get("hinglish"):
        note += " [user speaks Hinglish, Roman script]"
    return f"{i}. {s['kind']}: {note}"


def teacher_prompt(persona: dict, name: str, steps: list[dict]) -> str:
    style = "\n".join(f'- user: "{u}" / you: "{a}"' for u, a in persona.get("chat_examples", []))
    plan = "\n".join(describe(i + 1, s, name) for i, s in enumerate(steps))
    return f"""Write one evening of conversation between a user at home in India and their TV's voice assistant.
The assistant is {persona['prompt']}
The assistant's style, for flavour only. Never reuse these lines or their titles; write fresh ones:
{style}

Rules for the user's lines: short and natural, as spoken to a TV. English unless marked Hinglish. For VERBATIM turns,
use the given line exactly. Never write the assistant's name except in the greeting.
Rules for the assistant's replies ("say"):
- In character, witty, warm or sharp as the character would be. React to what the user actually said.
- One or two short sentences, at most 25 words. English only, never Hindi words. No emoji, no stage directions,
  no asterisks, no lists.
- suggest: suggest exactly one real movie or show, different from earlier ones tonight, title in double quotes
  (like "Dune"). Vary your picks: Indian and international, films and series, all genres.
- play_it: the TV now plays the last title you suggested. Confirm briefly and name it.
- suggest_multi: exactly three different real titles, each in double quotes, in one or two short sentences.
- play_nth: the TV plays the title the user picked from your three. Confirm briefly and name that title.
- Commands: the TV does it. Confirm in a few words. Never claim anything else happened.
- Recall questions: answer correctly from this conversation and name the exact thing (exact title, name, feeling,
  app, or the exact words). Never make up something that was not said.
- Never claim to control anything in a chat turn.

The evening, one line per turn ({len(steps)} turns):
{plan}

Answer with JSON: {{"turns": [{{"user": "...", "say": "..."}}, ...]}} with exactly {len(steps)} turns, in order.
Turns of kind webq also have a "query" field."""


def ask(llm: str, prompt: str) -> str:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.8, "top_p": 0.95, "max_tokens": 4000,
            "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_object"}}
    req = urllib.request.Request(llm + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
SINGLE_QUOTED = re.compile(r"(?<![\w'])'([A-Z0-9][^'\n]{0,40}?)'(?![\w'])")
BAD_SAY = re.compile(r"[*\u0900-\u097F]|\(|\[|:\)|\bbhai\b|\byaar\b|\bhai\b|\bkya\b|\bnahi\b|\bacch?ha\b", re.I)


def check(steps: list[dict], turns: list[dict]) -> tuple[list[dict] | None, str]:
    if len(turns) != len(steps):
        return None, f"turns {len(turns)} != {len(steps)}"
    track = ev.Tracker([{**s, "text": t.get("user", "")} for s, t in zip(steps, turns)])
    out, multi = [], []
    for s, t in zip(steps, turns):
        user, say = (t.get("user") or "").strip(), (t.get("say") or "").translate(QUOTES).strip()
        say = SINGLE_QUOTED.sub(r'"\1"', say)  # 'Title' -> "Title"
        if not user or not say:
            return None, "empty line"
        if s["kind"] in ("command", "cannot", "garbled", "rude", "negation", "webv", "offnot", "offyes",
                         "suggest_multi", "play_nth", "cold_chat", "recall_last", "vchat", "cold_play") or s.get("verbatim"):
            user = s["text"]
        if BAD_SAY.search(say) or not say.isascii() or len(say.split()) > 32:
            return None, f"bad say: {say}"
        if s["kind"] == "suggest" and not re.search(r'"[^"]{2,40}"', say):  # the title in double quotes
            return None, f"no title: {say}"
        decision = {"action": "chat"}
        if s["kind"] == "cold_play":
            decision = {"action": "play"}
        if s["kind"] == "command":
            decision = {k: s[k] for k in ("action", "app", "level", "query") if s.get(k)}
        elif s["kind"] == "webv":
            decision = {"action": "web_search", "query": s.get("query") or user}
        elif s["kind"] == "webq":
            q = (t.get("query") or "").strip()
            if not q or len(q.split()) > 8 or not q.isascii():
                return None, f"bad web query: {q!r}"
            decision = {"action": "web_search", "query": q}
        elif s["kind"] == "offyes":
            decision = {"action": "power_off"}
        elif s["kind"] == "play_it":
            if not track.picks:
                return None, "play_it without a pick"
            decision = {"action": "search", "query": track.picks[-1]}
        elif s["kind"] == "cold_chat" and re.search(r'"[^"]{2,40}"', say):
            return None, f"cold opener named a title: {say}"
        elif s["kind"] == "recall_last":
            prev = out[-1]["user"] if out else ""
            if not prev or not ev.score("overlap", [prev], say):
                return None, f"recall_last missed {prev!r}: {say}"
        elif s["kind"] == "suggest_multi":
            multi = list(dict.fromkeys(m.strip() for m in re.findall(r'"([^"]{2,40}?)[.,!?]?"', say)))
            if len(multi) != 3:
                return None, f"multi needs 3 titles: {say}"
            track.picks.extend(multi)
        elif s["kind"] == "play_nth":
            if len(multi) != 3:
                return None, "play_nth without three titles"
            decision = {"action": "search", "query": multi[s["idx"]]}
            if multi[s["idx"]].lower() not in say.lower():
                return None, f"play_nth names another title: {say}"
            track.played.append(multi[s["idx"]])
        if s["kind"] == "probe":
            kind, gold = track.gold(s)
            if kind and not ev.score(kind, gold, say):
                return None, f"probe {s['probe']} gold {gold}: {say}"
        if s["kind"] == "fact" and not any(g.lower() in user.lower() for g in s["gold"]) and s["fact"] != "feel":
            return None, f"fact lost: {user}"
        track.update(s, say, decision)
        out.append({"user": user, "decision": decision, "say": say, "kind": s["kind"],
                    **({"state": s["state"]} if s.get("state") else {})})
    return out, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--llm", default="http://127.0.0.1:8800")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--start", type=int, default=0, help="first seed (a new range gives new scripts)")
    ap.add_argument("--gaps", type=float, default=0.0, help="chance of a gap turn after each step (18 Dec gaps)")
    ap.add_argument("--focus", action="store_true", help="messy follow-ups and picks from three suggestions (20 Dec)")
    ap.add_argument("--out", default=str(OUT), help="output file (default data/brain/evenings.jsonl)")
    ap.add_argument("--focus3", nargs="+", metavar="ROWS", help="one12g: gap-row files (data/brain) for the round-4 gaps; "
                    "every evening also opens with a cold play it")
    ap.add_argument("--focus2", nargs=3, metavar=("VERIFIED", "MOOD_FILE", "COLD_FILE"),
                    help="one12f: verified gap rows, the file with mood_request rows, the cold_ambiguous rows (data/brain)")
    a = ap.parse_args()
    global GAPS, FOCUS
    GAPS, FOCUS, out_path = a.gaps, a.focus, Path(a.out)
    if a.focus3:
        for name in a.focus3:
            for line in open(REPO / "data" / "brain" / name):
                r = json.loads(line)
                d = json.loads(r["assistant"])
                F3_ROWS.append({"text": r["utterance"], "action": d["action"], "app": d.get("app", ""),
                                "level": d.get("level", 0), "query": d.get("query", ""),
                                "history": [{"text": h["user"], **{k: h["decision"].get(k, "") for k in ("action", "app",
                                            "level", "query")}} for h in r.get("history") or []]})
        cfgp = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))["persona"]
        for p in cfgp.values():
            for n in p["names"][:2]:
                NAMES_OF[n.lower()] = p["names"]
        print(f"focus3: {len(F3_ROWS)} rows", flush=True)
    if a.focus2:
        def rows(name, family=None):
            for line in open(REPO / "data" / "brain" / name):
                r = json.loads(line)
                if family and r.get("family") != family:
                    continue
                d = json.loads(r["assistant"])
                yield {"text": r["utterance"], "action": d["action"], "app": d.get("app", ""),
                       "level": d.get("level", 0), "query": d.get("query", "")}
        GAP_ROWS[:] = [r for r in rows(a.focus2[0]) if r["action"] != "chat"]
        MOOD_ROWS[:] = [r["text"] for r in rows(a.focus2[1], "mood_request")]
        COLD_ROWS[:] = list(rows(a.focus2[2], "cold_ambiguous"))
        print(f"focus2: {len(GAP_ROWS)} gap rows, {len(MOOD_ROWS)} mood, {len(COLD_ROWS)} cold", flush=True)
    cfg = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))
    personas = cfg["persona"]
    pids = list(personas)
    weights = [4 if i == 0 else 1 for i in range(len(pids))]  # the default persona answers most turns
    titles = [t for t in tomllib.load(open(REPO / "data" / "brain" / "vocab.toml", "rb"))["titles"] if t[:1].isupper()]
    can, cannot = command_pool()
    done = {json.loads(l)["seed"] for l in open(out_path)} if out_path.exists() else set()
    seeds = [s for s in range(a.start, a.start + a.n) if s not in done]
    print(f"{len(done)} done, {len(seeds)} to go; {len(can)} commands, {len(cannot)} cannot", flush=True)
    stats = {"ok": 0, "bad": 0}

    def one(seed: int):
        rng = random.Random(seed)
        pid = rng.choices(pids, weights)[0]
        names = personas[pid]["names"][:2]
        steps = script(rng, names, titles, can, cannot)
        try:
            raw = ask(a.llm, teacher_prompt(personas[pid], names[0], steps))
            turns, why = check(steps, json.loads(raw).get("turns", []))
        except Exception as e:  # noqa: BLE001
            turns, why = None, f"error {e}"
        return seed, pid, turns, why

    with ThreadPoolExecutor(a.workers) as pool, open(out_path, "a") as f:
        for seed, pid, turns, why in pool.map(one, seeds):
            if turns:
                stats["ok"] += 1
                f.write(json.dumps({"seed": seed, "persona": pid, "turns": turns}, ensure_ascii=False) + "\n")
                f.flush()
            else:
                stats["bad"] += 1
                if stats["bad"] <= 40 or stats["bad"] % 50 == 0:
                    print(f"drop {seed} ({pid}): {why[:160]}", flush=True)
            if (stats["ok"] + stats["bad"]) % 100 == 0:
                print(stats, flush=True)
    print("final", stats)


if __name__ == "__main__":
    main()
