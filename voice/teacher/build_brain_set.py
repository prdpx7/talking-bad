"""Merges brain training files into data/brain/train.jsonl with the current prompt format.

Every row gets its system prompt rebuilt with the current wording: same persona, screen and volume,
the TV tools plus a random set of home groups. Rows whose utterance is in the test set are dropped.
Run: cd voice/teacher && uv run build_brain_set.py train-all.jsonl train-ws.jsonl train-v2.jsonl
"""

import csv
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_server as ls  # noqa: E402

DATA = ls.REPO / "data" / "brain"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--compact", action="store_true", help="compact prompt and answer (fine-tuned small brains)")
    ap.add_argument("--out", default="train.jsonl")
    ap.add_argument("--random-recap", type=float, default=0.0,
                    help="share of rows without history that get 1-3 unrelated earlier turns (the live prompt has a recap)")
    args = ap.parse_args()
    cfg = ls.load_personas()
    apps = list(ls.APP_NAMES.values())
    brain = ls.Brain(cfg, "unused")
    brain.legacy = False  # full tool lines: next/previous/seek/stop/skip_intro (brains from lfm350c6 on)
    test = {r[1].lower() for r in csv.reader(open(DATA / "gold.tsv"), delimiter="\t") if r and not r[0].startswith("#")}
    home = [g for g in ls.TOOLS if g not in ls.TV_TOOLS]
    rng = random.Random(11)
    out, seen, dropped = [], set(), 0
    pool = []  # (utterance, decision) of command rows, for unrelated recaps
    for name in args.files:
        for line in open(DATA / name):
            r = json.loads(line)
            d = json.loads(r["assistant"])
            if d.get("action") not in (None, "chat", "web_search") and not r.get("history"):
                pool.append((r["utterance"], {k: v for k, v in d.items() if k != "say"}))
    screens = ["home screen"] + apps
    for name in args.files:
        for line in open(DATA / name):
            r = json.loads(line)
            key = (r["utterance"].lower(), r["persona"])
            if r["utterance"].lower() in test or key in seen:
                dropped += 1
                continue
            seen.add(key)
            # Every prompt is rebuilt with the current wording: same persona, screen, volume and tool list
            # (old rows without one get the TV tools plus a random set of home groups).
            m = re.search(r"On screen now: (.*?)\. Volume: (\d+|None)\.", r["system"])
            state = {"screen": m.group(1), "volume": m.group(2)} if m else \
                {"screen": rng.choice(screens), "volume": rng.choice([5, 10, 15, 20, 30, 40, 60])}
            if not r.get("history") and pool and rng.random() < args.random_recap:
                r["history"] = [{"user": u, "decision": d} for u, d in rng.sample(pool, rng.randint(1, 3))]
            tools = [t for t in r.get("tools", []) if t in ls.TOOLS]
            if not tools:
                tools = ls.TV_TOOLS + rng.sample(home, rng.choice([0, 0, 1, 2, 3, len(home)]))
                rng.shuffle(tools)
            brain.tools = tools
            r["tools"] = tools
            if r.get("family"):  # teacher gap rows: the brain hears the misheard words, character name removed
                brain.last = None
                r["user"] = brain.pick_persona(r["utterance"])[1].strip(" ,.") or r["utterance"]
            # Follow-ups: the turns before become the prompt's recap, as the live brain sees them.
            lines = cfg["persona"][r["persona"]].get("lines", {})

            def said(d):
                key = {"select": "nav", "up": "nav", "down": "nav", "left": "nav", "right": "nav"}.get(d["action"], d["action"])
                opts = lines.get(key) or lines.get("nav") or ["Done."]
                return rng.choice(opts).format(app=d.get("app", ""), query=d.get("query", ""), level=d.get("level", ""))
            brain.timeline = [(0.0, r["persona"], brain.pick_persona(h["user"])[1].strip(" ,.") or h["user"],
                               {"say": said(h["decision"]), **h["decision"]}) for h in r.get("history", [])]
            row_apps = sorted(set(apps) | set(r.get("apps_extra", [])))
            if args.compact:
                r["system"] = brain.prompt_compact(r["persona"], row_apps, state)
                r["assistant"] = json.dumps(brain.compact_answer(json.loads(r["assistant"])), ensure_ascii=False)
            else:
                r["system"] = brain.prompt(r["persona"], row_apps, state)
            brain.timeline = []
            out.append(r)
    # Rare actions: repeat their known-correct (template) rows up to MIN_PER_ACTION.
    MIN_PER_ACTION = 80
    by = {}
    for r in out:
        by.setdefault(json.loads(r["assistant"])["action"], []).append(r)
    for a, rows in by.items():
        gold = [r for r in rows if r.get("gold")] or rows
        while len(rows) < MIN_PER_ACTION:
            rows.append(rng.choice(gold))
            out.append(rows[-1])
    rng.shuffle(out)
    with open(DATA / args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    actions = {}
    for r in out:
        a = json.loads(r["assistant"])["action"]
        actions[a] = actions.get(a, 0) + 1
    print(f"wrote {len(out)} rows (dropped {dropped} test or duplicate rows)")
    print(dict(sorted(actions.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
