"""Try several fine-tuning setups for one character and keep the best adapter per style.

Usage: uv run sweep.py CHARACTER [--samples 2]

Styles: calm, excited, plus any style named in the character's `aliases` (characters.toml).
For each setup in VARIANTS: train a LoRA adapter (finetune.py), then score it in every
style (evaluate.py --no-files). The base model without an adapter is scored too.
  score = similarity - 0.5 * word error rate - 0.05 * rhythm distance
Writes data/teacher-runs/<character>/sweep.csv and best.json ({style: adapter dir or "base"}).
Reference clips come from pick_reference.py; run it first for each style.
"""

import argparse
import csv
import json
import re
import subprocess
import sys
import tomllib

from common import REPO, RUNS

VARIANTS = {
    "r32": {"lr": 1e-4, "rank": 32, "boost": 1, "epochs": 10},
    "r32-boost3": {"lr": 1e-4, "rank": 32, "boost": 3, "epochs": 10},
    "r64": {"lr": 2e-4, "rank": 64, "boost": 1, "epochs": 10},
    "r64-boost3": {"lr": 2e-4, "rank": 64, "boost": 3, "epochs": 10},
    "r32-light": {"lr": 1e-4, "rank": 32, "boost": 2, "epochs": 5},
}


def styles_for(name: str) -> list[str]:
    cfg = tomllib.loads((REPO / "data" / "characters.toml").read_text())["character"].get(name, {})
    return sorted({"calm", "excited", *cfg.get("aliases", {}).values()})


def run(args: list[str]) -> str:
    out = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout[-2000:], out.stderr[-3000:])
        raise SystemExit(f"failed: {' '.join(args)}")
    return out.stdout


def score(name: str, style: str, adapter: str | None, samples: int) -> dict:
    args = ["evaluate.py", name, "--style", style, "--samples", str(samples), "--no-files"]
    if adapter:
        args += ["--adapter", adapter]
    m = re.search(r"RESULT sim=([\d.]+) wer=([\d.]+) rhythm=([\d.]+)", run(args))
    sim, err, rhy = (float(x) for x in m.groups())
    return {"sim": sim, "wer": err, "rhythm": rhy, "score": sim - 0.5 * err - 0.05 * rhy}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("character")
    ap.add_argument("--samples", type=int, default=2)
    args = ap.parse_args()
    name, styles = args.character, styles_for(args.character)
    rows = []
    for style in styles:
        rows.append({"variant": "base", "style": style, "adapter": "base", **score(name, style, None, args.samples)})
        print(rows[-1], flush=True)
    for variant, v in VARIANTS.items():
        run(["finetune.py", "train", name, "--variant", variant, "--lr", str(v["lr"]), "--rank", str(v["rank"]),
             "--boost", str(v["boost"]), "--epochs", str(v["epochs"])])
        adapter = str(RUNS / name / f"output-{variant}" / "new_lang_adapter")
        for style in styles:
            rows.append({"variant": variant, "style": style, "adapter": adapter,
                         **score(name, style, adapter, args.samples)})
            print(rows[-1], flush=True)

    with open(RUNS / name / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best = {s: max((r for r in rows if r["style"] == s), key=lambda r: r["score"]) for s in styles}
    (RUNS / name / "best.json").write_text(json.dumps({s: r["adapter"] for s, r in best.items()}, indent=1))
    for s, r in best.items():
        print(f"{name} {s}: best {r['variant']} score {r['score']:.3f} sim {r['sim']:.3f} "
              f"wer {r['wer']:.2f} rhythm {r['rhythm']:.2f}")


if __name__ == "__main__":
    main()
