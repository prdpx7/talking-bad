"""Re-scores saved tvbench results against the current gold labels (gold.tsv, testset files) without re-running.

Run: python3 tools/rescore.py NAME [NAME ...]   (data/bench/NAME.json; prints typed / voice / live)
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import tvbench as tb  # noqa: E402


def main() -> int:
    tests = {}
    for name in ("real", "live"):
        for line in open(REPO / "data" / "testset" / f"{name}.jsonl"):
            g = json.loads(line)
            tests[g["clip"]] = {k: g.get(k, "") for k in ("action", "app", "query")} | {"alt": g.get("alt", [])}
    for name in sys.argv[1:]:
        res = json.load(open(REPO / "data" / "bench" / f"{name}.json"))["results"]
        out = []
        for suite in ("actions", "audio", "live"):
            rows = res.get(suite) or []
            if not rows:
                continue
            ok = n = 0
            ordered = [g for g in tb.gold_rows() if g["action"] != "chat"]  # same order as the actions suite ran them
            for i, r in enumerate(rows):
                g = ordered[i] if suite == "actions" else tests.get(r.get("clip"))
                if suite == "actions" and g["text"] != r.get("user"):
                    raise SystemExit(f"{name}: actions row {i} does not match gold.tsv order")
                if not g or not g.get("action"):
                    continue
                n += 1
                ok += tb.action_ok(g, r.get("decision") or {})
            out.append(f"{ {'actions': 'typed', 'audio': 'voice', 'live': 'live'}[suite]} {ok}/{n} {ok / n * 100:.1f}%")
        print(f"{name:20} " + "  ".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
