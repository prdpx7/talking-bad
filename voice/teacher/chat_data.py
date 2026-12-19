"""Training conversations for the chat model (server/chat.py), from teacher evenings (data/brain/evenings.jsonl).

Each evening is replayed the way the edge server feeds chat.py: the persona's fixed system prompt (Chat.prefix),
command turns noted as the server notes them (the spoken line, plus "(Put on <title> on <app>.)" when a title
played), and recall questions with the "(Facts: ...)" hint chat.py adds. Only replies to turns the brain sends to
chat are trained ("train": True); command turns are context.
"""

import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "server"))
import chat  # noqa: E402

COMMAND_KINDS = {"command", "play_it", "offyes"}  # the brain acts; chat only hears about it
# Hindi and other Indian titles sound bad in the English character voices (user, 19 Dec): a reply suggesting one is
# trained only when the user asked for Indian content. data/brain/indian-titles.json: suggested titles the teacher
# classed as Indian films or shows.
_INDIAN_FILE = REPO / "data" / "brain" / "indian-titles.json"
INDIAN = {t.lower() for t in json.loads(_INDIAN_FILE.read_text())} if _INDIAN_FILE.exists() else set()
ASKED_INDIAN = re.compile(r"\b(?:hindi|bollywood|desi|indian|tamil|telugu|malayalam|kannada|punjabi|marathi|bengali|"
                          r"south|srk|shah ?rukh|salman|aamir|akshay|ranbir|ranveer|alia|deepika|hrithik|amitabh|"
                          r"ajay|kartik|ayushmann|rajkummar|prabhas|rajinikanth|allu|vijay|kareena|katrina|priyanka)\b",
                          re.I)
# Machine talk the teacher sometimes wrote for the calm characters ("The system is functioning within expected
# parameters", "What is your query?"): kept as context, never trained.
MACHINE = re.compile(r"\b(?:query|queries|parameters?|processing|system is|the system|functioning|my programming|"
                     r"I am a tool|for your entertainment|digital ecosystem|operational|input)\b", re.I)


def evening_msgs(c: "chat.Chat", pid: str, turns: list[dict], strip) -> list[dict]:
    c.history[pid].clear()
    c.suggested[pid].clear()
    c.played.clear()
    c.last[pid] = time.time()
    trained = []  # indexes (into the history) of replies to train
    for t in turns:
        user = strip(t["user"]).strip(" ,.") or t["user"]
        d = t.get("decision") or {}
        say = (t.get("say") or "").strip()
        if not say:
            continue
        if t.get("kind") in COMMAND_KINDS or d.get("action") not in (None, "chat", "web_search"):
            done = say
            played = ""
            if d.get("query") and d.get("action") in ("search", "open_app"):
                played = d["query"]
                done += f' (Put on {d["query"]}' + (f' on {d["app"]}' if d.get("app") else "") + ".)"
            c.note(pid, user, done, played)
            continue
        text = user + c.facts(pid, user)
        h = c.history[pid]
        h += [{"role": "user", "content": text}, {"role": "assistant", "content": say}]
        titles = [x.lower() for x in chat.TITLE.findall(say.translate(chat.QUOTES))]
        unasked_indian = any(x in INDIAN for x in titles) and not ASKED_INDIAN.search(user)
        if not say.startswith("suggest:") and not MACHINE.search(say) and not unasked_indian:
            trained.append(len(h) - 1)
        for title in chat.TITLE.findall(say.translate(chat.QUOTES)):
            if len(title.split()) <= 6 and title not in c.suggested[pid]:
                c.suggested[pid].append(title)
        c.last[pid] = time.time()
    msgs = [*c.prefix(pid)]
    for i, m in enumerate(c.history[pid]):
        msgs.append({**m, "train": i in trained} if m["role"] == "assistant" else m)
    return msgs


def build(evenings: list[dict], personas: dict, strip, lore: bool = False) -> list[list[dict]]:
    """lore=False trains without the fact-sheet line (chat12b recipe; the live prompt adds it, which scored best)."""
    if not lore:
        personas = {k: {kk: vv for kk, vv in v.items() if kk != "lore"} for k, v in personas.items()}
    c = chat.Chat("http://unused", personas, slot_dir_ok=False)
    return [evening_msgs(c, e["persona"], e["turns"], strip) for e in evenings if e["persona"] in personas]


if __name__ == "__main__":  # show one conversation
    import tomllib
    personas = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))["persona"]
    ev = json.loads(open(REPO / "data" / "brain" / "evenings.jsonl").readline())
    for m in build([ev], personas, lambda s: s)[0]:
        print(m["role"], m.get("train", ""), "|", m["content"][:160].replace("\n", " / "))
