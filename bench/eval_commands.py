"""Scores server/commands.py: how many rows it takes (coverage) and how many of those are right (precision).
Precision must stay at 100%: a row it takes never reaches the LLM.

Sets: data/brain/gold.tsv (hand labels), data/collect/prompts.jsonl (generated prompts with labels), and
data/testset/real.jsonl (real turns, labelled text).
Run: python3 bench/eval_commands.py [-v]
"""
import csv
import json
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "server"))
import brain  # noqa: E402
import commands  # noqa: E402

LEVEL = {"volume_set", "up", "down", "left", "right"}


def ok(got: dict, want: dict) -> bool:
    if got["action"] != want["action"]:
        return False
    if want.get("app") and got["app"] != want["app"]:
        return False
    if want["action"] in LEVEL and int(want.get("level") or 1) != int(got["level"] or 1):
        return False
    q, w = commands.key(got["query"]), commands.key(want.get("query") or "")
    return not w or (w in q or q in w)


def main():
    verbose = "-v" in sys.argv
    cfg = tomllib.load(open(REPO / "data" / "personas.toml", "rb"))
    mind = brain.Brain(cfg, "http://unused")
    apps = {a: [n.lower() for n in brain.Brain.spoken_names(a)] for a in brain.APP_NAMES.values()}
    vocab = tomllib.load(open(REPO / "data" / "collect" / "vocab.toml", "rb"))
    titles = {commands.key(t) for t in vocab["titles"] + cfg.get("picks", [])}
    sets = {}
    gold = [r for r in csv.reader(open(REPO / "data" / "brain" / "gold.tsv"), delimiter="\t") if r and not r[0].startswith("#")]
    sets["gold"] = [(r[1], {"action": r[2], "app": r[3], "level": int(r[4] or 0), "query": r[5]}) for r in gold]
    p = REPO / "data" / "collect" / "prompts.jsonl"
    if p.exists():
        sets["prompts"] = [(r["text"], r) for r in map(json.loads, open(p))]
    p = REPO / "data" / "testset" / "real.jsonl"
    if p.exists():
        sets["real"] = [(r["text"], r) for r in map(json.loads, open(p)) if "action" in r]
    for name, rows in sets.items():
        took = right = 0
        for text, want in rows:
            _, rest = mind.pick_persona(text)
            got = commands.parse(brain.clean_text(rest, mind.mishears), apps, titles)  # as Brain.decide
            if got is None:
                if verbose and want["action"] in ("volume_up", "volume_down", "open_app", "up", "down", "select", "pause"):
                    print(f"  [{name}] miss {text!r} ({want['action']})")
                continue
            took += 1
            if ok(got, want):
                right += 1
            else:
                print(f"  [{name}] WRONG {text!r}: got {got} want {want['action']} {want.get('app', '')} {want.get('query', '')}")
        print(f"{name:8} took {took}/{len(rows)} ({took / len(rows):.0%}), right {right}/{took}")


if __name__ == "__main__":
    main()
