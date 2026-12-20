"""Teacher-written command rows for the kinds of turns the brain misses in real use (data/testset/live.jsonl).

Each family names the gold action rule; the teacher writes varied requests (English, Hinglish, with or without a
character's name), how a speech recognizer might mishear them, and for follow-ups the turn before. Rows whose
text is in a test set are dropped. Output rows have the train-compact format (build_brain_set.py rebuilds the
prompt; "history" becomes the prompt's recap).

Run: cd voice/teacher && uv run make_gap_rows.py --out gap-rows-1219.jsonl [--per-family 300] [--llm URL]
Check: uv run make_gap_rows.py --verify gap-rows-1219.jsonl --out gap-rows-1219v.jsonl
  The teacher labels every row again from the brain's own prompt, without the family hint; a row is kept only
  when both labels agree on the action (and on the app, when one is set).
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
sys.path.insert(0, str(REPO / "server"))
import brain  # noqa: E402

DATA = REPO / "data" / "brain"
ACTIONS = {a for g in brain.TOOLS.values() for a in g[0]} | {"chat"}

# name: (what to write, allowed gold actions, needs a turn before)
FAMILIES = {
    "next_episode": ("asks for the next or previous episode (skip to next episode, put the next one on, agla episode "
                     "laga, previous episode). action next or previous. Not d-pad moves.", {"next", "previous"}, False),
    "seek": ("jumps within what is playing: forward or back by minutes or seconds (take it 10 minutes forward, go back "
             "30 seconds, 5 minute aage kar, thoda peeche). action seek, level = seconds (negative = back).",
             {"seek"}, False),
    "relative_number": ("raises or lowers volume or TV brightness BY an amount (increase brightness by 10, volume 20 "
                        "aur badhao, turn it down by 5). action volume_up/volume_down/brightness_up/brightness_down "
                        "with level = the amount. Mix in some 'set X to N' requests: those are volume_set or "
                        "brightness_set with level N.",
                        {"volume_up", "volume_down", "brightness_up", "brightness_down", "volume_set",
                         "brightness_set"}, False),
    "follow_more": ("a follow-up to the turn before that changed volume or brightness: more, a bit more, increase by 30 "
                    "more, by 100%, aur, thoda aur, less, kam. The gold action continues the earlier one (same "
                    "family, same direction unless the user reverses it). Give the turn before as history.",
                    {"volume_up", "volume_down", "brightness_up", "brightness_down", "volume_set", "brightness_set"},
                    True),
    "state_complaint": ("complains about the picture or sound without a command word (brightness is still at minimum, "
                        "it's too dark, I can't hear anything, too loud yaar, screen bahut dim hai). Gold: the action "
                        "that fixes it (brightness_up, volume_up, volume_down, brightness_down).",
                        {"brightness_up", "brightness_down", "volume_up", "volume_down"}, False),
    "cannot": ("asks for something a TV voice remote cannot do or a question about a person or the assistant itself: "
               "search on Google, open the browser, call someone, order food, is <character> available, are you "
               "up, what is your model size, can you hear me. action chat.", {"chat"}, False),
    "filler": ("short filler or a fragment with no request (cool, this one, almost won, okay, hmm, so, yeah bro, "
               "nice, I want to watch..., and play a..., what is...). action chat. Never a d-pad move or select.",
               {"chat"}, False),
    "recommend": ("asks for a recommendation, often ruling one title out (I don't want to watch <title>, suggest "
                  "something from <actor>; kuch accha batao; what should I watch tonight). action chat. Only when "
                  "the user names a title to PLAY is it search.", {"chat", "search"}, False),
    "stop": ("stops or pauses what is playing, short and often clipped (stop it, ruk ja, hold on, pause kar, bas). "
             "action pause.", {"pause"}, False),
    # Contrast families (round 2, 19 Dec): lfm350c6 over-learned complaints and brightness.
    "lights_vs_screen": ("either the ROOM lights (lights on karo, bulb band kar, light 30 percent pe kar, kamre ki "
                         "light dim karo: lights_on/lights_off/lights_set) or the TV SCREEN brightness, said with "
                         "screen/TV/picture/brightness words (screen ki brightness badhao, TV is too bright: "
                         "brightness_up/brightness_down/brightness_set). Half each.",
                         {"lights_on", "lights_off", "lights_set", "brightness_up", "brightness_down",
                          "brightness_set"}, False),
    "not_a_command": ("sounds like a command but asks nothing of the TV: about the voice, the character or the "
                      "assistant (I want to change the voice, change the character, stop talking, shut up, why did "
                      "you open YouTube again, you keep doing that, full, louder voice please, this one is boring). "
                      "action chat.", {"chat"}, False),
    "title_only": ("just a movie or show title, maybe with a number or a filler word, no verb (Transformers 1, "
                   "Interstellar, Shawshank Redemption, the office season 2, KGF 2 yaar). action search, query = "
                   "the title.", {"search"}, False),
    "rude": ("rude, angry or swearing at the assistant without asking for anything (shut the fuck up, you're "
             "useless, bakwas band kar, chup kar bc, fuck off). action chat. Never power_off, seek or a key.",
             {"chat"}, False),
    "app_title": ("opens a named app AND plays a title in it (open Starfish and play <title>, Netflix pe <title> "
                  "chala, play <title> on Prime). action search with app = that app and query = the title only.",
                  {"search"}, False),
    # Round 3 (20 Dec): one12e misses and spurious shortcuts.
    "select_this": ("confirms what is highlighted on screen, in any app (ise kholo, isko open karo, ye wala kholo, "
                    "open this one, select kar, ok dabao, haan yahi, enter). action select. Never open_app.",
                    {"select"}, False),
    "too_loud": ("says the sound is too loud or asks to lower it, often Hinglish, often without the word volume "
                 "(bahut tez hai, awaaz kam kar, itna loud kyun hai, dheere karo, kaan phat gaye). action volume_down.",
                 {"volume_down"}, False),
    "close_this": ("annoyed, wants to leave what is on screen (ye kya bakwas hai band kar, hatao isko, ye nahi dekhna "
                   "wapas jao, close this, get me out of here). action back. Never power_off.", {"back"}, False),
    "web_hinglish": ("asks a fact question that needs the internet, in Hinglish or English, about films, stars, "
                     "cricket, news (shah rukh ki agli movie kaunsi hai, kal ka match kisne jeeta, pushpa 2 ka box "
                     "office kitna hua). action web_search, query = a short search query (at most 6 words). Never a "
                     "d-pad move.", {"web_search"}, False),
    "app_search": ("searches inside a named app, often for a short name or acronym (youtube pe TVF search kar, "
                   "netflix pe money heist dhundo, search CID on YouTube, BB ki vines youtube pe). action search with "
                   "that app and query = the name exactly as said.", {"search"}, False),
    "play_something": ("asks to put on something good without naming a title. With an app named (netflix pe kuch "
                       "accha lagao): open_app with that app. With no app (bhai kuch accha lagao, put something on): "
                       "search with app YouTube and query trending.", {"open_app", "search"}, False),
    "mood_request": ("says what kind of thing they feel like watching, no title (I want to watch a comedy movie, kuch "
                     "horror dikhao, something light tonight, ek thriller chahiye). action chat: the assistant "
                     "suggests one title. Never search a genre or an unrelated show.", {"chat"}, False),
    "cold_ambiguous": ("a short line with nothing before it that could name a title: play it, chalao, forward, aage, "
                       "next, agla, start it, ok go, or a short garbled fragment. play it / chalao / start it: play "
                       "(resume what is on screen). next / agla: next. forward / aage alone: chat (ask how far). "
                       "Garbled: chat. Never search, never invent a title.", {"play", "next", "chat"}, False),
    # Round 4 (20 Dec, one12g): untrained gaps from the audit. {full_names} and {name_titles} come from the config.
    "talk_to_full": ("half the rows: the user asks for or about one of the characters by FULL name ({full_names}): I "
                     "want to talk to <full name>, is <full name> available, get me <full name>, <full name> se baat "
                     "karni hai. action chat (that character answers; nothing opens). The other half: the user asks to "
                     "play or watch a show whose title has a character's name ({name_titles}): play it, watch it, "
                     "Netflix pe lagao. action search, query = the title.", {"chat", "search"}, False),
    "seek_for": ("a jump said loosely, often after another jump: for 10 minutes, another 5 minutes, 2 minute aur, "
                 "10 minute forward, thoda aur aage 30 second. action seek, level = seconds (negative = back). Never "
                 "volume.", {"seek"}, True),
    "brightness_by": ("raises or lowers brightness BY an amount (increase brightness by 10, brightness 20 aur badhao, "
                      "thoda kam karo brightness 15 se). action brightness_up or brightness_down with level = the amount. "
                      "Never brightness_set unless the user says set or to.", {"brightness_up", "brightness_down"}, False),
    "previous_episode": ("asks for the previous episode (pichle episode pe jao, pichla episode lagao, go to the last "
                         "episode, previous episode chala). action previous. Never back or a d-pad move.",
                         {"previous"}, False),
    "capability": ("asks whether the assistant can do something it cannot (can you search on Google, can you call my "
                   "mom, can you order pizza, kya tum WhatsApp bhej sakte ho, can you browse the internet). action "
                   "chat. Never search.", {"chat"}, False),
}

PROMPT = """You write training data for a TV voice assistant in an Indian home. The user speaks English, Hindi or
Hinglish (Hindi in Latin letters), casually, sometimes rudely. Write {n} different user turns of this kind:
{what}

Rules:
- Every row MUST be of this kind, and its decision.action MUST be one of: {allowed}.
- About half English, a third Hinglish, the rest mixed. Vary length, politeness and word order.
- About a third start with a character's name: {names}.
- "heard": how an on-device speech recognizer might write it: often the same; sometimes a word misheard by sound
  (names: {misheard}; brightness -> "bright less", "tightness"; stop it -> "top it"), a dropped first word, or numbers
  as digits. Keep it plausible, never random.
- "decision": JSON with action and only the keys that matter: app, level (integer), query.
  Actions: {actions}. Apps: {apps}.
{history_rule}
Answer JSON: {{"rows": [{{"user": "...", "heard": "...", "decision": {{...}}{history_key}}}, ...]}}"""


def ask(llm: str, prompt: str, seed: int) -> str:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.9, "top_p": 0.95, "max_tokens": 6000,
            "seed": seed, "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_object"}}
    req = urllib.request.Request(llm + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def norm(t: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", t.lower()))


def test_texts() -> set[str]:
    out = set()
    for line in open(DATA / "gold.tsv"):
        if line.strip() and not line.startswith("#"):
            out.add(norm(line.split("\t")[1]))
    for name in ("real.jsonl", "live.jsonl", "hinglish.jsonl"):
        p = REPO / "data" / "testset" / name
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                out |= {norm(r.get("text", "")), norm(r.get("moonshine", ""))}
                out |= {norm(h) for h in r.get("history", [])}
    out.discard("")
    return out


def clean(d: dict) -> dict | None:
    if not isinstance(d, dict) or d.get("action") not in ACTIONS:
        return None
    out = {"action": d["action"]}
    for k in ("app", "level", "query"):
        v = d.get(k)
        if v in (None, "", 0):
            continue
        if k == "level":
            try:
                v = int(v)
            except (TypeError, ValueError):
                return None
        out[k] = v
    return out


def verify(a) -> None:
    cfg = brain.load_personas()
    b = brain.Brain(cfg, "unused")
    b.legacy = False  # judge with the full tool lines
    apps = sorted(set(brain.APP_NAMES.values()) | {"Starfish"})
    rows = [json.loads(l) for l in open(DATA / a.verify)]

    def judge(r):
        b.timeline = [(0.0, r["persona"], h["user"], {"say": "", **h["decision"]}) for h in r.get("history", [])]
        system = b.prompt_compact(r["persona"], apps, {"screen": "home screen", "volume": 20},
                                  tools=list(brain.TOOLS))
        b.timeline = []
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": r["utterance"]}],
                "temperature": 0, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"}}
        req = urllib.request.Request(a.llm + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(json.loads(resp.read())["choices"][0]["message"]["content"])
        except Exception:  # noqa: BLE001
            return {}

    kept, drop = [], {}
    with ThreadPoolExecutor(a.workers) as ex:
        for r, j in zip(rows, ex.map(judge, rows)):
            d = json.loads(r["assistant"])
            same = isinstance(j, dict) and j.get("action") == d["action"] and \
                (not d.get("app") or str(j.get("app", "")).lower() == d["app"].lower())
            if same and d["action"] == "chat" and not r.get("history"):  # the server's rules read it as a command
                b.last = None
                pid, text = b.pick_persona(r["utterance"])
                fast = b.decide_fast(pid, text.strip(" ,.") or r["utterance"], apps)
                same = not (fast and fast.get("action") not in ("chat", None))
            if same:
                kept.append(r)
            else:
                drop[r["family"]] = drop.get(r["family"], 0) + 1
    with open(DATA / a.out, "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)} of {len(rows)} -> {DATA / a.out}; dropped by family {drop}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", help="label this file's rows again and keep the ones that agree")
    ap.add_argument("--per-family", type=int, default=300)
    ap.add_argument("--batch", type=int, default=30)
    ap.add_argument("--llm", default="http://127.0.0.1:8800")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--families", default="", help="comma list: generate only these families")
    a = ap.parse_args()
    if a.verify:
        return verify(a)
    personas = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))["persona"]
    names = sorted({n for p in personas.values() for n in p["names"][:2]})
    misheard = "; ".join(f"{p['names'][0]} -> {'/'.join(p['names'][2:5])}" for p in personas.values()
                         if len(p["names"]) > 2) + "; other names spelled by sound"
    apps = sorted(set(brain.APP_NAMES.values()) | {"Starfish"})
    actions = ", ".join(sorted(ACTIONS))
    test = test_texts()
    jobs = []
    full_names = sorted({p["prompt"].split(":")[0].strip() for p in personas.values() if " " in p["prompt"].split(":")[0].strip()}
                        | {n.title() for p in personas.values() for n in p["names"] if " " in n and not n.startswith(("mr ", "mister "))})
    name_words = {n.split()[0] for p in personas.values() for n in p["names"]}
    vocab = tomllib.load(open(DATA / "vocab.toml", "rb")).get("titles", [])
    name_titles = sorted({t for t in vocab if any(w in t.lower().split() for w in name_words)})
    for fam, (what, allowed, hist) in FAMILIES.items():
        what = what.replace("{full_names}", ", ".join(full_names) or "a character's first and last name") \
                   .replace("{name_titles}", ", ".join(name_titles) or "a show named after a character")
        if a.families and fam not in a.families.split(","):
            continue
        boost = 3 if fam == "filler" else 1  # the teacher keeps few fillers (it drifts to commands)
        for i in range(max(1, boost * a.per_family // a.batch)):
            p = PROMPT.format(n=a.batch, what=what, allowed=", ".join(sorted(allowed)), names=", ".join(names), misheard=misheard, actions=actions,
                              apps=", ".join(apps),
                              history_rule=("- \"history\": the turn before, as {\"user\": \"...\", \"decision\": "
                                            "{...}}." if hist else ""),
                              history_key=(', "history": {"user": "...", "decision": {...}}' if hist else ""))
            jobs.append((fam, allowed, hist, p, 1000 * len(jobs) + i))

    def run(job):
        fam, allowed, hist, p, seed = job
        try:
            return fam, allowed, hist, json.loads(ask(a.llm, p, seed)).get("rows", [])
        except Exception as e:  # noqa: BLE001
            print(f"{fam}: {e}", flush=True)
            return fam, allowed, hist, []

    rng = random.Random(19)
    pids = list(personas)
    out, seen, drop = [], set(), {"test": 0, "dup": 0, "bad": 0}
    with ThreadPoolExecutor(a.workers) as ex:
        for fam, allowed, hist, rows in ex.map(run, jobs):
            for r in rows:
                if not isinstance(r, dict):
                    drop["bad"] += 1
                    continue
                user, heard = (r.get("user") or "").strip(), (r.get("heard") or r.get("user") or "").strip()
                dec = r.get("decision") if isinstance(r.get("decision"), dict) else {}
                if dec.get("action") == "play" and dec.get("query"):  # "play <title>" is a search for the title
                    dec = {**dec, "action": "search"}
                d = clean(dec)
                if d and d["action"] == "chat":
                    d = {"action": "chat"}
                if d and fam == "app_title" and (not d.get("app") or d["app"].lower() not in user.lower()):
                    d = None  # the app must be the one the user named
                h = r.get("history") if hist else None
                hd = clean(h.get("decision")) if isinstance(h, dict) else None
                if not user or not d or d["action"] not in allowed or (hist and not (hd and h.get("user"))):
                    drop["bad"] += 1
                    continue
                if norm(user) in test or norm(heard) in test:
                    drop["test"] += 1
                    continue
                key = (norm(heard), json.dumps(hd, sort_keys=True) if hd else "")
                if key in seen:
                    drop["dup"] += 1
                    continue
                seen.add(key)
                said = [p for p in pids if any(n.lower() in user.lower() for n in personas[p]["names"])]
                row = {"system": "", "user": user, "utterance": heard, "persona": said[0] if said else rng.choice(pids),
                       "gold": False, "family": fam, "assistant": json.dumps(d, ensure_ascii=False)}
                if hd:
                    row["history"] = [{"user": h["user"].strip(), "decision": hd}]
                if d.get("app") == "Starfish":
                    row["apps_extra"] = ["Starfish"]
                out.append(row)
    with open(DATA / a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in out:
        by[r["family"]] = by.get(r["family"], 0) + 1
    print(f"{len(out)} rows -> {DATA / a.out}; dropped {drop}; by family {by}")


if __name__ == "__main__":
    main()
