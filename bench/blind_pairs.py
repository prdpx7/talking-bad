"""Blinded character comparison: the same chat prompts from two tvbench runs, shown as Model A / Model B in a random
order per pair. The key is written to a separate file, to be opened only after grading.

Run: python3 bench/blind_pairs.py RUN1 RUN2 [--n 40] [--seed 1220]
Output: data/bench/blind-<RUN1>-<RUN2>.json (pairs) and data/bench/blind-<RUN1>-<RUN2>.key.json (which is which)
"""

import argparse
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHAT_KINDS = {"chat", "pchat", "suggest", "joke", "greet", "fact", "probe"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run1")
    ap.add_argument("run2")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1220)
    a = ap.parse_args()
    runs = [json.load(open(REPO / "data" / "bench" / f"{r}.json"))["results"]["memory"] for r in (a.run1, a.run2)]
    by = [{(t["evening"], t["user"]): t for t in run if t.get("kind") in CHAT_KINDS and t.get("reply")} for run in runs]
    common = sorted(set(by[0]) & set(by[1]))
    rng = random.Random(a.seed)
    rng.shuffle(common)
    pairs, key = [], []
    for i, k in enumerate(common[:a.n]):
        x, y = by[0][k], by[1][k]
        flip = rng.random() < 0.5
        A, B = (y, x) if flip else (x, y)
        pairs.append({"id": i, "persona": x["persona"], "kind": x["kind"], "user": k[1], "A": A["reply"], "B": B["reply"]})
        key.append({"id": i, "A": a.run2 if flip else a.run1, "B": a.run1 if flip else a.run2})
    base = REPO / "data" / "bench" / f"blind-{a.run1}-{a.run2}"
    Path(f"{base}.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=1))
    Path(f"{base}.key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(pairs)} pairs of {len(common)} shared prompts -> {base}.json (key in {base.name}.key.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
