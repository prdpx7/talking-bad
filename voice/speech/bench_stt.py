"""Scores speech-to-text methods on the household recordings: word error rate and exact matches.

Run (teacher environment):
  cd voice/teacher && uv run ../speech/bench_stt.py whisper-hint whisper-plain whisper-hindi \
      whisper-lora:turbo-hinglish llama-audio:http://127.0.0.1:8803/v1
Appends one JSON line per method to data/speech/bench.jsonl. Transcripts are cached per method in
data/voice-samples/<rec>/heard-<method>.json; delete a cache file to re-run a method.
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "voice" / "teacher"))
import eval_voice  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--rec", default="rec1")
    args = ap.parse_args()
    out = REPO / "data" / "speech"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in args.methods:
        t = time.time()
        r = eval_voice.stt_score(args.rec, m)
        row = {"method": m, "rec": args.rec, "wer": round(r["wer"], 3), "exact": r["exact"], "total": r["total"],
               "seconds": round(time.time() - t, 1), "time": time.strftime("%F %T")}
        rows.append(row)
        with open(out / "bench.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{m:45} WER {row['wer']:.1%}  exact {row['exact']}/{row['total']}", flush=True)
    print("\n| method | WER | exact |\n|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | {r['wer']:.1%} | {r['exact']}/{r['total']} |")


if __name__ == "__main__":
    main()
