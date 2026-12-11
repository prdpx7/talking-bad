"""Scores a brain LLM against the hand-labelled set data/brain/gold.tsv.

A row passes when the action matches, plus the app (if the gold row names one), the level (for
volume_set and counted moves) and the query (case-insensitive, either contains the other).
Run: cd voice/teacher && uv run eval_brain.py [--llm http://127.0.0.1:8800/v1] [--no-rules]
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_server as ls  # noqa: E402

GOLD = ls.REPO / "data" / "brain" / "gold.tsv"


def load_gold() -> list[dict]:
    keys = ["persona", "utterance", "action", "app", "level", "query", "say", "tools"]
    rows = [r for r in csv.reader(open(GOLD), delimiter="\t") if r and not r[0].startswith("#")]
    return [dict(zip(keys, r + [""] * (8 - len(r)))) | {"level": int(r[4] or 0)} for r in rows]


def tools_for(g: dict) -> list[str]:
    """'' = TV tools plus every home group; 'tv' = TV tools only."""
    return ls.TV_TOOLS if g["tools"] == "tv" else list(ls.TOOLS)


def check(g: dict, d: dict) -> list[str]:
    errs = []
    if d.get("action") != g["action"]:
        return [f"action {d.get('action')} != {g['action']}"]
    if g["app"] and d.get("app") != g["app"] and not (g["app"] == "YouTube" and not d.get("app")):  # "" searches YouTube
        errs.append(f"app {d.get('app')!r} != {g['app']!r}")
    if g["action"] in ("volume_set", "ac_set", "fan_set", "timer_set", "brightness_set") or (
            g["action"] in ("up", "down", "left", "right", "lights_set") and g["level"] > 1):
        if int(d.get("level") or 0) != g["level"]:
            errs.append(f"level {d.get('level')} != {g['level']}")
    if g["query"]:
        a, b = (d.get("query") or "").lower(), g["query"].lower()
        if not a or (a not in b and b not in a):
            errs.append(f"query {d.get('query')!r} != {g['query']!r}")
    return errs


def score(llm: str, no_rules: bool = False, no_examples: bool = False, workers: int = 4, compact: bool = False) -> dict:
    """Runs the gold set. Returns {"ok", "total", "acc", "mean_s", "by_action", "fails"}."""
    cfg = ls.load_personas()
    apps = list(ls.APP_NAMES.values())
    gold = load_gold()

    def run(g):
        brain = ls.Brain(cfg, llm)
        brain.no_rules = no_rules
        brain.compact = compact
        if no_examples:
            brain.examples = lambda pid: []
        brain.default = g["persona"]
        brain.tools = tools_for(g)
        pid, text = brain.pick_persona(g["utterance"])
        t = time.time()
        try:
            d = brain.decide(pid, text, apps, {"screen": "home screen", "volume": 20})
        except Exception as e:  # noqa: BLE001
            d = {"action": f"error {e}"}
        return g, d, check(g, d), time.time() - t

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(run, gold))
    ok = sum(1 for _, _, e, _ in results if not e)
    by = {}
    for g, _, e, _ in results:
        by.setdefault(g["action"], [0, 0])[0 if e else 1] += 1
    return {"ok": ok, "total": len(results), "acc": ok / len(results),
            "mean_s": sum(t for *_, t in results) / len(results),
            "by_action": {a: f"{p}/{f + p}" for a, (f, p) in sorted(by.items())},
            "fails": [f"{g['utterance']!r}: {'; '.join(e)}" for g, _, e, _ in results if e]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="http://127.0.0.1:8800/v1")
    ap.add_argument("--no-rules", action="store_true", help="score the LLM alone, without the rule shortcuts")
    ap.add_argument("--no-examples", action="store_true", help="no few-shot turns (for fine-tuned models)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compact", action="store_true", help="compact prompt and answer (compact fine-tunes)")
    args = ap.parse_args()
    r = score(args.llm, args.no_rules, args.no_examples, args.workers, args.compact)
    for f in r["fails"]:
        print(f"FAIL {f}")
    print(json.dumps(r["by_action"]))
    print(f"score {r['ok']}/{r['total']} = {r['acc']:.1%}, mean {r['mean_s']:.2f}s per turn")


if __name__ == "__main__":
    main()
