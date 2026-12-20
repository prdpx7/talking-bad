"""Scrubs contradictory labels out of the one-model training files (audit, 20 Dec).

Rules (one clean mapping each):
- Key presses and select must fit the words (brain.not_meant): "Iska next part kahan hai?" -> right, "Pi server down
  ho gaya" -> down are label noise. "next / agla / pichla episode, part" -> next / previous.
- "band kar": the TV (tv, television, screen) -> power_off; a device the home does not have controlled (fan, AC,
  light) -> chat; sound (music, gaana, volume, awaaz, shor) -> mute; an app, show or what is on screen -> back;
  rude ("apni bakwas band kar") -> chat. Anything else is left alone.
- "bahut tez hai" about the sound -> volume_down (rain lookalikes stay chat).
- "kuch accha lagao" with an app named -> open_app that app; with no app -> chat (the character suggests a title).

Command chains (train-compact rows): the reply is a canned line chosen by action at training time, so a row is
relabelled; a chat row that should suggest a title is dropped (its canned reply would be "I can't do that").
Teacher evenings: the reply was written for the old label, so an evening with a contradicting turn is dropped.

Run: cd voice/teacher && uv run scrub_labels.py [IN OUT]   (no args: the files in EVENINGS and CHAINS)
"""

import collections
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "brain"
sys.path.insert(0, str(REPO / "server"))
import brain  # noqa: E402

EVENINGS = {"evenings-clean-1220.jsonl": "evenings-scrub-1220.jsonl",
            "evenings-focus-1220-noisy-p250c.jsonl": "evenings-focus-1220-scrub.jsonl",
            "evenings-focus2-1220c-noisy.jsonl": "evenings-focus2-1220-scrub.jsonl"}
CHAINS = ("train-compact-v5.jsonl", "train-compact-v5s.jsonl")

MOVES = brain.MOVES | {"select"}
NEXT = re.compile(r"\b(?:next|agla|agle|agli)\b.*\b(?:episode|part|song|video|ep)\b|\b(?:episode|part)\b.*\b(?:next|agla|agle)\b", re.I)
PREV = re.compile(r"\b(?:pichla|pichle|pichli|previous|last)\b.*\b(?:episode|part|song|video|ep)\b", re.I)
BAND = re.compile(r"\bbandh?\s*(?:kar|karo|kardo|karde|karna|kar do|kar de|karo na)\b|\bbandh? karo\b", re.I)
TV = re.compile(r"\b(?:tv|t\.v|television|telly|screen)\b", re.I)
DEVICE = re.compile(r"\b(?:fan|pankha|ac|a\.c|light|lights|bulb|geyser|cooler|heater|alarm|ac's)\b", re.I)
SOUND = re.compile(r"\b(?:music|gaana|gana|gaane|song|songs|volume|awaaz|aawaz|awaz|sound|shor|dholak|aawaaz)\b", re.I)
RUDE = re.compile(r"\bbakwas\b|\bbakbak\b", re.I)
SCREEN = re.compile(r"\b(?:ye|yeh|ise|isko|iss|is|movie|show|video|episode|content|program|programme|channel|category|"
                    r"serial|film|cartoon)\b", re.I)
TEZ = re.compile(r"\bbahut tez hai\b", re.I)
RAIN = re.compile(r"\b(?:baarish|barish|hawa|rain|chal|bhaag|dimaag|smart)\b", re.I)
ACCHA = re.compile(r"\bkuch\s+(?:accha|achha|acha|badhiya|mast)\b.*\b(?:lagao|laga|chalao|chala|dikhao|dikha|laga do|"
                   r"chala do|lagaa|lagaao)\b", re.I)
APPS = {re.sub(r"\s+", " ", n.lower()): label for label in set(brain.APP_NAMES.values())
        for n in [label] + list(brain.Brain.spoken_names(label))}


def app_in(text: str) -> str:
    t = text.lower()
    hits = [label for n, label in APPS.items() if n and re.search(rf"\b{re.escape(n)}\b", t)]
    return max(hits, key=len) if hits else ""


_MIND: list = []


def heard_by_model(text: str) -> str:
    """The text without the persona's name, as the server passes it on (brain.pick_persona)."""
    if not _MIND:
        import tomllib
        _MIND.append(brain.Brain(tomllib.load(open(REPO / "data" / "personas.toml", "rb")), ""))
    _MIND[0].last = None
    return _MIND[0].pick_persona(text)[1]


def target(text: str, d: dict) -> dict | None:
    """The clean label for this turn, or None when no rule applies (keep the label as it is)."""
    text = heard_by_model(text)
    a = d.get("action", "chat")
    if a in MOVES and brain.not_meant(a, text):
        if NEXT.search(text):
            return {"action": "next"}
        if PREV.search(text):
            return {"action": "previous"}
        return {"action": "drop"}
    if BAND.search(text):
        if TV.search(text):
            return {"action": "power_off"}
        if RUDE.search(text):
            return {"action": "chat"}
        if DEVICE.search(text):
            return {"action": "chat"}
        if SOUND.search(text):
            return {"action": "mute"}
        if app_in(text) or SCREEN.search(text):
            return {"action": "back"}
        return None
    if TEZ.search(text) and not RAIN.search(text):
        return {"action": "volume_down"}
    if ACCHA.search(text):
        app = app_in(text)
        return {"action": "open_app", "app": app} if app else {"action": "chat"}
    return None


def same(d: dict, t: dict) -> bool:
    return d.get("action") == t["action"] and (not t.get("app") or d.get("app") == t["app"])


def rule_of(text: str, d: dict) -> str:
    text = heard_by_model(text)
    a = d.get("action", "chat")
    if a in MOVES and brain.not_meant(a, text):
        return "key"
    if BAND.search(text):
        return "band kar"
    if TEZ.search(text) and not RAIN.search(text):
        return "bahut tez"
    if ACCHA.search(text):
        return "kuch accha"
    return ""


def main() -> int:
    stats = collections.Counter()
    evenings = {sys.argv[1]: sys.argv[2]} if len(sys.argv) == 3 else EVENINGS  # one evenings file: IN OUT
    for src, dst in evenings.items():
        evs = [json.loads(x) for x in open(DATA / src)]
        keep = []
        for e in evs:
            bad = ""
            for t in e["turns"]:
                tg = target(t["user"], t["decision"])
                if tg and not same(t["decision"], tg):
                    bad = rule_of(t["user"], t["decision"])
                    stats[(src, bad, "dropped evening")] += 1
                    break
            if not bad:
                keep.append(e)
        (DATA / dst).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in keep))
        print(f"{src}: kept {len(keep)} of {len(evs)} evenings -> {dst}")
    if len(sys.argv) == 3:
        for k, v in sorted(stats.items()):
            print(f"  {v:4d}  {' | '.join(k)}")
        return 0
    rows = [json.loads(x) for x in open(DATA / CHAINS[0])]
    out = []
    for r in rows:
        d = json.loads(r["assistant"])
        tg = target(r["utterance"], d)
        if tg and tg["action"] == "chat" and rule_of(r["utterance"], d) == "kuch accha":
            stats[("chains", "kuch accha", "dropped (canned reply would be 'I can't')")] += 1
            continue
        if tg and not same(d, tg):
            rule = rule_of(r["utterance"], d)
            if tg["action"] == "drop" or (tg["action"] == "chat" and rule == "kuch accha"):
                stats[("chains", rule, "dropped")] += 1
                continue
            new = {k: v for k, v in d.items() if k in ("say",)}
            new.update(tg)
            r = {**r, "assistant": json.dumps(new, ensure_ascii=False)}
            stats[("chains", rule, f"relabelled {d.get('action')} -> {tg['action']}")] += 1
        out.append(r)
    (DATA / CHAINS[1]).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{CHAINS[0]}: kept {len(out)} of {len(rows)} rows -> {CHAINS[1]}")
    print("\nchanges:")
    for k, v in sorted(stats.items()):
        print(f"  {v:4d}  {' | '.join(k)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
