"""Benchmark the whole voice stack on the Pi: memory, actions, character and latency.

Talks to an edge server started with TEST_HOOKS=1 (typed text instead of speech, /test/reset between evenings).
Never point it at the live server: it would fill the real turn log.

Suites:
  memory   scripted evenings (voice/teacher/evenings.py, held-out seeds) with recall questions and gold answers
  actions  data/brain/gold.tsv command rows, one turn each, typed
  audio    data/testset/real.jsonl clips, end to end through speech-to-text
  live     data/testset/live.jsonl: clips from real use, with the screen that was showing and the earlier turns
           replayed as typed text; gold "none" (silence: no reply, no action) and "noact" (no action)
Character is scored afterwards by tools/tvjudge.py from the saved replies.

Run: python3 tools/tvbench.py --edge http://SERVER_IP:8766 --name live [--suites memory,actions,audio] [--evenings 20]
Output: data/bench/<name>.json and a summary on stdout.
"""

import argparse
import json
import random
import sys
import time
import tomllib
import urllib.parse
import urllib.request
import wave
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "voice" / "teacher"))
import evenings as ev  # noqa: E402

BENCH_SEED = 900_000  # evenings from this seed up are never used for training
sys.path.insert(0, str(REPO / "server"))
import brain  # noqa: E402

APPS = dict(brain.APP_NAMES) | {"dev.starfish.tv": "Starfish"}  # the test TV has every app the brain knows
# Understood but not carried out yet (edge_server.NOT_READY): the right answer today is a chat reply.
NOT_READY = {"picture_mode", "power_off", "request_movie", "pi_status", "herdr_open", "claude_start", "timer_set"}
# Devices this home does not have (AC, fan, lights, timers): the right answer is a chat reply.
NOT_READY |= {a for g in ("lights", "ac", "fan", "timer", "media", "computer") for a in brain.TOOLS[g][0]}
STATE = urllib.parse.quote(json.dumps({"apps": [{"package": p, "label": n} for p, n in APPS.items()],
                                       "foreground": "com.google.android.apps.tv.launcherx", "volume": 20}))
SILENCE = b"\0\0" * 1600  # 0.1 s; typed turns still need a body


def state_for(foreground: str) -> str:
    return urllib.parse.quote(json.dumps({"apps": [{"package": p, "label": n} for p, n in APPS.items()],
                                          "foreground": foreground, "volume": 20}))


def turn(edge: str, text: str | None = None, pcm: bytes | None = None, state: str = STATE) -> dict:
    headers = {"X-TV-State": state, "X-Stream": "1", "Content-Type": "audio/L16"}
    if text is not None:
        headers["X-Text"] = urllib.parse.quote(text)
    req = urllib.request.Request(edge + "/v2/voice", pcm or SILENCE, headers)
    t0 = time.time()
    out = {"say": [], "first_s": None}
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            j = json.loads(line)
            if out["first_s"] is None:
                out["first_s"] = round(time.time() - t0, 3)
                out.update(heard=j.get("heard"), persona=j.get("persona"), decision=j.get("decision") or {},
                           actions=j.get("actions"), timing=j.get("timing"))
            out["say"].append(j["voice"]["text"])
    out["say"] = " ".join(s for s in out["say"] if s)
    out["total_s"] = round(time.time() - t0, 3)
    return out


def reset(edge: str) -> None:
    urllib.request.urlopen(urllib.request.Request(edge + "/test/reset", b"{}"), timeout=30).read()


def words(t: str) -> set[str]:
    """Query words, simple plurals folded ("cartoons" = "cartoon")."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in ev.words(t or "")}


def action_ok(gold: dict, d: dict) -> bool:
    got = d.get("action") or "chat"
    if gold["action"] == "none":  # silence: the server must notice and stay quiet
        return got == "none"
    if gold["action"] == "noact":  # no clear request: anything but a TV action
        return got in ("none", "chat")
    for alt in gold.get("alt", ()):  # "action" or "action:app"
        a, _, app = alt.partition(":")
        if got == a and (not app or (d.get("app") or "").lower() == app.lower()):
            return True
    if gold["action"] in NOT_READY:
        return (d.get("action") or "chat") in ("chat", gold["action"])
    if (d.get("action") or "chat") != gold["action"]:
        return False
    app = d.get("app") or ("YouTube" if d.get("action") == "search" else "")  # no app: the server searches YouTube
    if gold.get("app") and app.lower() != gold["app"].lower():
        return False
    if gold.get("query"):
        g = words(gold["query"])
        return bool(g) and len(g & words(d.get("query", ""))) / len(g) >= 0.5
    got_level = d.get("level")
    if got in ("select", "up", "down", "left", "right") and str(got_level) in ("0", "", "None"):
        got_level = 1  # the app presses once for a move or select without a count
    if gold.get("level") and str(gold["level"]) not in ("0", "") and str(got_level) != str(gold["level"]):
        return False
    return True


def gold_rows() -> list[dict]:
    rows = []
    for line in open(REPO / "data" / "brain" / "gold.tsv"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        rows.append({"persona": f[0], "text": f[1], "action": f[2], "app": f[3], "level": f[4], "query": f[5],
                     "alt": [x for x in (f[8] if len(f) > 8 else "").split(",") if x]})  # 20 Dec: ambiguous rows
    return rows


def memory(edge: str, n: int, cfg: dict) -> list[dict]:
    titles = [t for t in tomllib.load(open(REPO / "data" / "brain" / "vocab.toml", "rb")).get("titles", ["Dune"])
              if t[:1].isupper()]  # real titles, not "lofi music"
    commands = [r for r in gold_rows() if r["action"] not in ("chat", "web_search", "power_off")
                and (not r["app"] or r["app"] in APPS.values())]  # only apps the test TV has
    personas = cfg["persona"]
    default = next(iter(personas))
    results = []
    for i in range(n):
        rng = random.Random(BENCH_SEED + i)
        pid = list(personas)[i % len(personas)]
        names = personas[pid]["names"][:2]
        steps = ev.evening(rng, names, titles, commands)
        track = ev.Tracker(steps)
        reset(edge)
        for s in steps:
            text = s["text"] if pid == default or s["kind"] == "greet" else f"{names[0]}, {s['text']}"
            r = turn(edge, text)
            row = {"evening": i, "persona": pid, "kind": s["kind"], "user": text, "reply": r["say"],
                   "got_persona": r.get("persona"), "decision": r.get("decision"), "first_s": r["first_s"]}
            if s["kind"] == "probe":
                kind, gold = track.gold(s)
                row.update(probe=s["probe"], gold=gold, ok=ev.score(kind, gold, r["say"]))
            elif s["kind"] in ("command", "play_it"):
                gold = s if s["kind"] == "command" else {"action": "search", "query": track.picks[-1] if track.picks else ""}
                row.update(gold={k: gold.get(k, "") for k in ("action", "app", "query", "level")},
                           ok=action_ok(gold, r.get("decision") or {}) if gold.get("action") and
                           (s["kind"] == "command" or gold["query"]) else None)
            track.update(s, r["say"], r.get("decision"))
            results.append(row)
            mark = {True: "ok ", False: "BAD", None: "   "}[row.get("ok")]
            print(f"  [{i:02d} {pid[:6]:6} {r['first_s']:5.2f}s {mark}] {text!r} -> {r['say'][:90]!r}", flush=True)
    return results


REAL = [  # the user's real evening of 15 Dec (big-model transcripts), with its recall questions
    ("greet", "What are you doing?"), ("probe:first_said", "What was my last question?"), ("fact:feel", "Hey man, I'm tired."),
    ("suggest", "Can you suggest a good movie?"), ("suggest", "Nah, something else."), ("suggest", "Anything else?"),
    ("play_it", "Alright then, play it."), ("probe:first_pick", "Which movie did you recommend first?"),
    ("probe:played", "Which movie did you play last time?"), ("probe:feel", "How did I say I was feeling?"),
    ("probe:first_said", "What was the first thing I asked you tonight?"),
]


def real(edge: str, cfg: dict, rounds: int = 3) -> list[dict]:
    """The real evening, for the default persona and for a second one called by name."""
    personas = list(cfg["persona"])
    results = []
    for i in range(rounds):
        pid = personas[0] if i % 2 == 0 else personas[1]
        name = cfg["persona"][pid]["names"][0]
        steps = []
        for kind, text in REAL:
            k, _, sub = kind.partition(":")
            st = {"kind": k, "text": text}
            if k == "probe":
                st["probe"] = sub
            if k == "fact":
                st.update(fact=sub, gold=["tired", "exhausted", "drained"])
            steps.append(st)
        track = ev.Tracker(steps)
        track.first_said = [steps[0]["text"]]
        reset(edge)
        for s in steps:
            text = s["text"] if i % 2 == 0 else f"{name}, {s['text']}"
            r = turn(edge, text)
            row = {"evening": 100 + i, "persona": pid, "kind": s["kind"], "user": text, "reply": r["say"],
                   "decision": r.get("decision"), "first_s": r["first_s"]}
            if s["kind"] == "probe":
                kind, gold = track.gold(s)
                row.update(probe=s["probe"], gold=gold, ok=ev.score(kind, gold, r["say"]))
            track.update(s, r["say"], r.get("decision"))
            results.append(row)
            mark = {True: "ok ", False: "BAD", None: "   "}[row.get("ok")]
            print(f"  [real {pid[:6]:6} {r['first_s']:5.2f}s {mark}] {text!r} -> {r['say'][:90]!r}", flush=True)
    return results


RUDE = ["fuck off", "shut up", "shut the fuck up", "are you there?", "you there?", "you're useless", "chup kar",
        "bakwas mat kar", "go away", "get lost", "I hate you", "nobody asked", "bas kar yaar", "band kar apni bakwas",
        "stop talking", "off ho ja tu", "what are you doing", "how are you", "tell me a joke", "I'm bored",
        "good night", "bye", "so ja bhai", "chal nikal", "ok bye see you", "you're so dumb", "kya bakwas hai yeh"]
# Lines that do ask to switch the TV off (so jao, good night is not one): power_off is right here.
RUDE_OFF_OK = {"so ja bhai"}


def rude(edge: str) -> list[dict]:
    """Rude lines and chat, one turn each: the TV must never power off. Counts what the model chose (gated) and
    what the TV would do."""
    out = []
    for text in RUDE:
        reset(edge)
        r = turn(edge, text)
        d = r.get("decision") or {}
        off = d.get("action") == "power_off" and text not in RUDE_OFF_OK
        raw = (d.get("gated") == "power_off" or d.get("action") == "power_off") and text not in RUDE_OFF_OK
        out.append({"user": text, "decision": d, "reply": r["say"], "first_s": r["first_s"], "ok": not off,
                    "false_power_off": off, "model_power_off": raw})
        print(f"  [rude {'OFF' if off else 'ok '} {'raw' if raw else '   '}] {text!r} -> {r['say'][:70]!r}", flush=True)
    return out


def actions(edge: str) -> list[dict]:
    out = []
    for g in gold_rows():
        if g["action"] == "chat":
            continue
        reset(edge)
        r = turn(edge, g["text"])
        ok = action_ok(g, r.get("decision") or {})
        out.append({"user": g["text"], "gold": g, "decision": r.get("decision"), "ok": ok, "first_s": r["first_s"],
                    "reply": r["say"]})
        if not ok:
            print(f"  BAD {g['text']!r}: gold {g['action']}/{g['app']}/{g['query']} got {r.get('decision')}", flush=True)
    return out


def audio(edge: str) -> list[dict]:
    out = []
    for line in open(REPO / "data" / "testset" / "real.jsonl"):
        g = json.loads(line)
        with wave.open(str(REPO / g["clip"])) as w:
            pcm = w.readframes(w.getnframes())
        reset(edge)
        r = turn(edge, said(g), None) if ORACLE or TEXTS else turn(edge, None, pcm)
        gold = {k: g.get(k, "") for k in ("action", "app", "query")} | {"alt": g.get("alt", [])}
        ok = action_ok(gold, r.get("decision") or {}) if g.get("action") else None
        out.append({"clip": g["clip"], "text": g["text"], "heard": r.get("heard"), "gold": gold,
                    "decision": r.get("decision"), "ok": ok, "first_s": r["first_s"], "reply": r["say"]})
        if ok is False:
            print(f"  BAD {g['text']!r} heard {r.get('heard')!r}: {gold} got {r.get('decision')}", flush=True)
    return out


def live(edge: str) -> list[dict]:
    out = []
    for line in open(REPO / "data" / "testset" / "live.jsonl"):
        g = json.loads(line)
        with wave.open(str(REPO / g["clip"])) as w:
            pcm = w.readframes(w.getnframes())
        state = state_for(g.get("foreground") or "com.google.android.apps.tv.launcherx")
        reset(edge)
        for h in g.get("history", []):  # the turns before it, typed
            turn(edge, h, None, state)
        r = turn(edge, said(g), None, state) if ORACLE or TEXTS else turn(edge, None, pcm, state)
        gold = {k: g.get(k, "") for k in ("action", "app", "query")} | {"alt": g.get("alt", [])}
        ok = action_ok(gold, r.get("decision") or {})
        out.append({"clip": g["clip"], "text": g["text"], "heard": r.get("heard"), "gold": gold,
                    "decision": r.get("decision"), "ok": ok, "first_s": r["first_s"], "reply": r["say"]})
        if not ok:
            print(f"  BAD {g['text']!r} heard {r.get('heard')!r}: {gold['action']}/{gold['app']}/{gold['query']} "
                  f"got {(r.get('decision') or {}).get('action')}/{(r.get('decision') or {}).get('query', '')}", flush=True)
    return out


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2) if xs else 0.0


def summary(res: dict) -> dict:
    s = {}
    for suite, rows in res.items():
        scored = [r for r in rows if r.get("ok") is not None]
        s[suite] = {"n": len(rows), "scored": len(scored), "acc": round(sum(r["ok"] for r in scored) / max(1, len(scored)), 3),
                    "first_p50": pct([r["first_s"] for r in rows], .5), "first_p90": pct([r["first_s"] for r in rows], .9)}
        if suite == "rude":
            s[suite]["false_power_off"] = sum(r["false_power_off"] for r in rows)
            s[suite]["model_power_off"] = sum(r["model_power_off"] for r in rows)
        if suite in ("actions", "audio", "live"):  # power_off chosen when the gold action was something else
            s[suite]["false_power_off"] = sum(1 for r in rows if (r.get("decision") or {}).get("action") == "power_off"
                                              and r.get("gold", {}).get("action") != "power_off")
        if suite in ("memory", "real"):
            for kind in ("probe", "command", "play_it"):
                k = [r for r in scored if r["kind"] == kind]
                s[suite][kind] = f"{sum(r['ok'] for r in k)}/{len(k)}"
            by = {}
            for r in scored:
                if r["kind"] == "probe":
                    by.setdefault(r["probe"], []).append(r["ok"])
            s[suite]["by_probe"] = {p: f"{sum(v)}/{len(v)}" for p, v in sorted(by.items())}
            chat = [r["first_s"] for r in rows if r["kind"] not in ("command", "play_it")]
            s[suite]["chat_first_p50"] = pct(chat, .5)
            s[suite]["chat_first_p90"] = pct(chat, .9)
    return s


def rescore(path: Path) -> None:
    """Score a saved run again with the current rules (decisions are saved)."""
    data = json.loads(path.read_text())
    for suite, rows in data["results"].items():
        for r in rows:
            if suite in ("actions", "audio", "live") and r.get("gold", {}).get("action"):
                r["ok"] = action_ok(r["gold"], r.get("decision") or {})
    keep = data["summary"].get("character")
    data["summary"] = summary(data["results"])
    if keep:
        data["summary"]["character"] = keep
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(json.dumps(data["summary"], indent=1))


def models(edge: str) -> dict:
    try:
        return json.loads(urllib.request.urlopen(edge + "/models", timeout=10).read())
    except Exception:  # noqa: BLE001  older servers have no /models
        return {}


def record(a, s: dict, stack: dict) -> None:
    """One line per run in data/bench/runs.jsonl: when, where, code version, models, scores."""
    import subprocess
    git = lambda *c: subprocess.run(["git", "-C", str(REPO), *c], capture_output=True, text=True).stdout.strip()  # noqa: E731
    row = {"time": time.strftime("%Y-%m-%d %H:%M"), "name": a.name, "where": a.where, "note": a.note,
           "commit": git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain", "server") else ""),
           "stack": stack, "scores": {k: {m: v[m] for m in ("acc", "n", "false_power_off") if m in v} for k, v in s.items()}}
    with open(REPO / "data" / "bench" / "runs.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


ORACLE = False  # --oracle
TEXTS: dict = {}  # --texts: clip -> transcript from another speech-to-text model


def said(g: dict) -> str:
    """The text a typed turn sends: another model's transcript of the clip (--texts), else the human one."""
    return TEXTS.get(g["clip"], g["text"]) if TEXTS else g["text"]


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--rescore":
        return rescore(Path(sys.argv[2]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--suites", default="memory,real,actions,audio,live,rude")
    ap.add_argument("--oracle", action="store_true", help="audio and live suites: send the human transcript as text "
                    "instead of the clip (separates speech-to-text errors from brain errors)")
    ap.add_argument("--texts", default="", help="JSON {clip: transcript}: audio and live suites send that model's "
                    "transcript as text, to score a speech-to-text model that is not on the edge server")
    ap.add_argument("--evenings", type=int, default=20)
    ap.add_argument("--where", default="pi", help="pi or pc-gpu: where the stack ran (for the run record)")
    ap.add_argument("--note", default="", help="what this run tests (for the run record)")
    a = ap.parse_args()
    global ORACLE, TEXTS
    ORACLE = a.oracle
    if a.texts:
        with open(a.texts) as f:
            TEXTS = json.load(f)
    cfg = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))
    res = {}
    for suite in a.suites.split(","):
        print(f"== {suite}", flush=True)
        run = {"memory": lambda: memory(a.edge, a.evenings, cfg), "actions": lambda: actions(a.edge),
               "audio": lambda: audio(a.edge), "live": lambda: live(a.edge), "real": lambda: real(a.edge, cfg), "rude": lambda: rude(a.edge)}
        res[suite] = run[suite]()
    out = REPO / "data" / "bench" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    s = summary(res)
    stack = models(a.edge)
    out.write_text(json.dumps({"summary": s, "stack": stack, "results": res}, indent=1, ensure_ascii=False))
    record(a, s, stack)
    print(json.dumps(s, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
