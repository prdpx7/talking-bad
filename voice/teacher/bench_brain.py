"""Benchmarks brain models the same way: gold-set accuracy, household voice accuracy, speed, size.

For each GGUF (default: every data/brain/models/*.gguf) and each quantization, it serves the model
with llama-server, scores eval_brain (LLM alone, no few-shot turns) and eval_voice, and appends one
JSON line per run to data/brain/bench.jsonl. --cpu also times it on CPU threads only, a stand-in
for a Pi or phone.

Run: cd voice/teacher && uv run bench_brain.py [--models a.gguf b.gguf] [--quants bf16,Q8_0,Q4_K_M] [--cpu]
Env: LLAMA_BIN = folder with llama-server and llama-quantize (default ~/.unsloth/llama.cpp/build/bin).
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_brain  # noqa: E402
import eval_voice  # noqa: E402
import live_server as ls  # noqa: E402

DATA = ls.REPO / "data" / "brain"
BIN = Path(os.environ.get("LLAMA_BIN", Path.home() / ".unsloth" / "llama.cpp" / "build" / "bin"))
PORT = 8810


def quantize(gguf: Path, quant: str) -> Path:
    if quant == "bf16":
        return gguf
    out = gguf.with_name(f"{gguf.stem}-{quant}.gguf")
    if not out.exists():
        subprocess.run([str(BIN / "llama-quantize"), str(gguf), str(out), quant], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


def serve(gguf: Path, cpu_threads: int = 0) -> subprocess.Popen:
    cmd = [str(BIN / "llama-server"), "-m", str(gguf), "--alias", "brain", "--host", "127.0.0.1", "--port", str(PORT),
           "-c", "4096", "--reasoning", "off"]
    cmd += ["-ngl", "0", "-t", str(cpu_threads), "-np", "1"] if cpu_threads else ["-ngl", "99", "-np", "4"]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1)
            return p
        except Exception:  # noqa: BLE001
            if p.poll() is not None:
                raise RuntimeError(f"llama-server failed for {gguf}")
            time.sleep(0.5)
    p.kill()
    raise RuntimeError(f"llama-server did not start for {gguf}")


def cpu_speed(threads: int, n: int = 20) -> float:
    """Mean seconds per turn on CPU only, over the first n gold sentences, one at a time."""
    cfg = ls.load_personas()
    apps = list(ls.APP_NAMES.values())
    times = []
    for g in eval_brain.load_gold()[:n]:
        brain = ls.Brain(cfg, f"http://127.0.0.1:{PORT}/v1")
        brain.no_rules, brain.examples, brain.tools = True, (lambda pid: []), eval_brain.tools_for(g)
        pid, text = brain.pick_persona(g["utterance"])
        t = time.time()
        try:
            brain.decide(pid, text, apps, {"screen": "home screen", "volume": 20})
        except Exception:  # noqa: BLE001
            pass
        times.append(time.time() - t)
    return sum(times) / len(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="GGUF files (default: data/brain/models/*.gguf, bf16 exports)")
    ap.add_argument("--quants", default="bf16,Q8_0,Q4_K_M")
    ap.add_argument("--cpu", type=int, default=0, help="also time on this many CPU threads (e.g. 4)")
    ap.add_argument("--rec", default="rec1")
    ap.add_argument("--compact", action="store_true", help="compact prompt and answer (compact fine-tunes)")
    args = ap.parse_args()
    models = [Path(m) for m in args.models] if args.models else sorted(
        p for p in (DATA / "models").glob("*.gguf") if not any(q in p.stem for q in ("-Q", "-q")))
    rows = []
    for m in models:
        for q in args.quants.split(","):
            g = quantize(m, q)
            row = {"model": m.stem, "quant": q, "compact": args.compact, "size_mb": round(g.stat().st_size / 1e6), "time": time.strftime("%F %T")}
            p = serve(g)
            try:
                b = eval_brain.score(f"http://127.0.0.1:{PORT}/v1", no_rules=True, no_examples=True, compact=args.compact)
                v = eval_voice.score(f"http://127.0.0.1:{PORT}/v1", args.rec, compact=args.compact)
                row.update(gold_acc=round(b["acc"], 3), gpu_s=round(b["mean_s"], 3), voice_acc=round(v["acc"], 3),
                           gold_fails=b["fails"], voice_fails=[x["said"] for x in v["rows"] if not x["pass"]])
            finally:
                p.kill()
                p.wait()
            if args.cpu:
                p = serve(g, args.cpu)
                try:
                    row["cpu_s"] = round(cpu_speed(args.cpu), 3)
                finally:
                    p.kill()
                    p.wait()
            rows.append(row)
            with open(DATA / "bench.jsonl", "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{row['model']:14} {q:7} {row['size_mb']:6} MB  gold {row['gold_acc']:.1%}  voice {row['voice_acc']:.1%}"
                  f"  gpu {row['gpu_s']:.2f}s" + (f"  cpu{args.cpu} {row['cpu_s']:.2f}s" if args.cpu else ""), flush=True)
    print("\n| model | quant | MB | gold | voice | GPU s | CPU s |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['quant']} | {r['size_mb']} | {r['gold_acc']:.1%} | {r['voice_acc']:.1%} | "
              f"{r['gpu_s']:.2f} | {r.get('cpu_s', '-')} |")


if __name__ == "__main__":
    main()
