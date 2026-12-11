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
    args = ap.parse_args()
    cfg = ls.load_personas()
    apps = list(ls.APP_NAMES.values())
    brain = ls.Brain(cfg, "unused")
    test = {r[1].lower() for r in csv.reader(open(DATA / "gold.tsv"), delimiter="\t") if r and not r[0].startswith("#")}
    home = [g for g in ls.TOOLS if g not in ls.TV_TOOLS]
    rng = random.Random(11)
    out, seen, dropped = [], set(), 0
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
            state = {"screen": m.group(1), "volume": m.group(2)} if m else {"screen": "home screen", "volume": 20}
            tools = [t for t in r.get("tools", []) if t in ls.TOOLS]
            if not tools:
                tools = ls.TV_TOOLS + rng.sample(home, rng.choice([0, 0, 1, 2, 3, len(home)]))
                rng.shuffle(tools)
            brain.tools = tools
            r["tools"] = tools
            if args.compact:
                r["system"] = brain.prompt_compact(r["persona"], apps, state)
                r["assistant"] = json.dumps(brain.compact_answer(json.loads(r["assistant"])), ensure_ascii=False)
            else:
                r["system"] = brain.prompt(r["persona"], apps, state)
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
