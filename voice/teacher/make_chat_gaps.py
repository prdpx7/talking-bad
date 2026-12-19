"""Teacher-written short dialogues for what the chat model does badly in real use (the past-session replay).

Families: quick answers (math, fixed facts) with the answer itself; "something else" after a suggestion; a
suggestion that rules a title out; unclear or clipped input (a short ask-again, never a greeting or a pitch);
small talk about the user's day. Each dialogue is 1-3 user turns. The teacher then rates every reply as the
character (tools/tvjudge.py scale); only dialogues whose replies all score 4 or more are kept.

Output: evenings format (persona, turns with user/decision/say/kind), read by chat_data.py like evenings.jsonl.
Run: cd voice/teacher && uv run make_chat_gaps.py --out chat-gaps-1219.jsonl [--per-family 300] [--llm URL]
"""

import argparse
import json
import random
import re
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "brain"

FAMILIES = {
    "quick_answer": "the user asks something with a fixed answer: simple math (10 plus 2, 15 times 3), a "
                    "trig value, a unit conversion, a capital city, days in a leap year, how to spell a word. "
                    "The reply gives the correct answer in the first sentence, in character. One turn.",
    "something_else": "turn 1: the user asks what to watch; the reply names one real title in double quotes. "
                      "Turns 2-3: the user turns it down (nah, something else, kuch aur, seen it, another one); "
                      "each reply names a DIFFERENT real title in double quotes, never one already named.",
    "ruled_out": "the user rules a title out and asks for something else, often by actor, genre or mood (I don't "
                 "want to watch Dangal, something with Shah Rukh Khan; not horror, a comedy). The reply names "
                 "one real matching title in double quotes, not the ruled-out one. One or two turns.",
    "unclear": "the user's words are clipped, garbled or a fragment (see what is, the full of, almost one, "
               "and play a, S, mm). The reply is a short ask-again in character, under 8 words, never a "
               "greeting, never a suggestion. One turn; vary the wording a lot.",
    "about_self": "the user asks the character about their own life and world as in the show (who is your wife, "
                  "where do you live, what was your job, who is your partner, do you have kids, what do you drive, "
                  "favourite food). The reply answers from the show, in character, one or two short sentences, "
                  "nothing invented that contradicts the show, no spoilers beyond the basics. One or two turns.",
    "greet_status": "the user greets or asks how the character is or what they are doing (hey, what's going on, "
                    "kya chal raha hai, what are you doing, how are you). The reply is a short line in the "
                    "character's own voice about their own life or mood, never a machine or an assistant (no "
                    "system, query, processing, parameters). One turn; vary it a lot.",
    "small_talk": "the user talks about their day or feelings, or teases the character (I'm tired, bad day at "
                  "work, you're slow today, I want to change the voice). The reply reacts in character in one "
                  "or two short sentences, no offer of help, no suggestion unless asked. One or two turns.",
}

WRITE = """Write {n} short dialogues between a user at home in India and their TV's voice assistant.
The assistant is {who}
How it talks (style only, do not reuse): {style}
Kind of dialogue: {what}
Rules: the user speaks English or Hinglish (Hindi in Latin letters). Replies: English only, plain spoken words,
at most 2 short sentences, no emojis, no stage directions, never "I'm here to help", never call the user by the
assistant's own name, never claim the TV did something.
Answer JSON: {{"dialogues": [{{"turns": [{{"user": "...", "say": "..."}}, ...]}}, ...]}}"""

RATE = """A TV voice assistant plays this character: {who}
Rate each reply from 1 to 5.
5: unmistakably this character's voice, witty or sharp, and it answers what the user said (a correct answer,
a new title, a short ask-again for unclear words). 1: generic, wrong, off-topic, or repeats a title already named.
{items}
Answer JSON: {{"scores": [n, ...]}} with one score per reply, in order."""


def ask(llm: str, prompt: str, seed: int, temperature: float) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": temperature, "top_p": 0.95,
            "max_tokens": 6000, "seed": seed, "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"}}
    req = urllib.request.Request(llm + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])


BAD = re.compile(r"[\u0900-\u097F*]|\(|\[|here to help|assist you|\bquery\b|parameters?|processing|the system|"
                 r"system is|checking the web|let me check|search(?:ing)? the web", re.I)
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
SINGLE_QUOTED = re.compile(r"(?<![\w'])'([A-Z0-9][^'\n]{0,40}?)'(?![\w'])")  # 'Title' -> "Title"


def turns_of(d: dict) -> list[dict]:
    """The dialogue's turns as {user, say}; the teacher sometimes writes user and reply as separate objects."""
    out, user = [], None
    for t in d.get("turns") or []:
        if not isinstance(t, dict):
            return []
        if t.get("user") and t.get("say"):
            out.append({"user": t["user"], "say": t["say"]})
            user = None
        elif t.get("user"):
            user = t["user"]
        elif t.get("say") and user:
            out.append({"user": user, "say": t["say"]})
            user = None
    for t in out:
        t["say"] = SINGLE_QUOTED.sub(r'"\1"', t["say"].translate(QUOTES)).strip()
        t["user"] = t["user"].strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-family", type=int, default=300, help="dialogues per family and persona group")
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--llm", default="http://127.0.0.1:8800")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--families", default="", help="comma list: only these families")
    a = ap.parse_args()
    personas = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))["persona"]
    jobs = []
    for fam, what in FAMILIES.items():
        if a.families and fam not in a.families.split(","):
            continue
        for pid, p in personas.items():
            style = " / ".join(f'"{u}" -> "{s}"' for u, s in p.get("chat_examples", []))
            boost = 3 if fam == "quick_answer" else 1  # most quick answers fail the rating
            for i in range(max(1, boost * a.per_family // len(personas) // a.batch)):
                who = p["prompt"] + (f" Facts of its life (use only these for questions about it): {p['lore']}"
                                     if p.get("lore") else "")
                jobs.append((fam, pid, WRITE.format(n=a.batch, who=who, style=style, what=what),
                             len(jobs)))

    def run(job):
        fam, pid, prompt, seed = job
        try:
            ds = ask(a.llm, prompt, seed, 0.9).get("dialogues", [])
        except Exception as e:  # noqa: BLE001
            print(f"{fam}/{pid}: {e}", flush=True)
            return []
        ds = [{"turns": turns_of(d)} for d in ds if isinstance(d, dict)]
        ds = [d for d in ds if d["turns"] and not any(BAD.search(t["say"]) for t in d["turns"])
              and not (fam == "ruled_out" and re.match(r"(?i)play\b", d["turns"][0]["user"]))]
        if not ds:
            return []
        flat = [(i, t) for i, d in enumerate(ds) for t in d["turns"]]
        items = "\n".join(f'{k + 1}. user: "{t["user"]}" / reply: "{t["say"]}"' for k, (_, t) in enumerate(flat))
        try:
            who = personas[pid]["prompt"] + (f" Facts of its life: {personas[pid]['lore']} A reply that contradicts "
                                             "these facts scores 1." if personas[pid].get("lore") else "")
            scores = ask(a.llm, RATE.format(who=who, items=items), seed, 0.0).get("scores", [])
        except Exception:  # noqa: BLE001
            return []
        if len(scores) != len(flat):
            return []
        worst = {}
        for (i, _), s in zip(flat, scores):
            worst[i] = min(worst.get(i, 5), int(s) if str(s).isdigit() else 0)
        kind = "chat" if fam in ("small_talk",) else fam
        return [{"persona": pid, "family": fam, "turns": [
            {"user": t["user"].strip(), "decision": {"action": "chat"}, "say": t["say"].strip(), "kind": kind}
            for t in d["turns"]]} for i, d in enumerate(ds) if worst.get(i, 0) >= 4]

    out = []
    with ThreadPoolExecutor(a.workers) as ex:
        for rows in ex.map(run, jobs):
            out += rows
    random.Random(19).shuffle(out)
    with open(DATA / a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = {}
    for r in out:
        by[r["family"]] = by.get(r["family"], 0) + 1
    print(f"{len(out)} dialogues kept -> {DATA / a.out}; by family {by}")


if __name__ == "__main__":
    main()
