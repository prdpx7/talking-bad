"""Judge trained Piper voices against their Chatterbox teacher and pick the best one.

For each candidate (an .onnx, or a checkpoint that is exported first) it speaks a fixed test list with
server/piper_speak.py (the same synthesis as the Pi) and measures:
  wer    Whisper large-v3-turbo word error rate (lower is better; Hindi titles left out of the list)
  sim    ECAPA speaker similarity to the teacher clips' mean voice (higher is better)
  speed  speech length / teacher on training lines (1.0 = same pace)
Pick: lowest wer, but a candidate within 0.01 wer of the best wins on sim.

Run: cd voice/teacher && uv run ../piper/judge_voice.py PERSONA CANDIDATE [CANDIDATE ...] [--json out.json]
CANDIDATE is a path to .onnx or .ckpt. Needs the piper venv (PIPER_DIR, default ../piper1-gpl).
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "voice" / "teacher"))
PIPER_PY = Path(os.environ.get("PIPER_DIR", REPO.parent / "piper1-gpl")) / ".venv" / "bin" / "python"
RENDER = """
import sys, json
sys.path.insert(0, %r)
import piper_speak
from piper_tts import PiperVoice
v = PiperVoice.load(sys.argv[1]); texts = json.load(open(sys.argv[2]))
for i, t in enumerate(texts):
    open(f"{sys.argv[3]}/{i}.wav", "wb").write(piper_speak.speak(v, t))
""" % str(REPO / "server")


def norm(t: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", t.lower().replace("-", " ")).split())


def test_list(p: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Fresh lines (never trained) and (clip id, text) training lines for the speed check."""
    d = REPO / "data" / "piper" / p
    trained = {line.split("|", 1)[1].strip() for line in open(d / "metadata.csv")}
    lines = tomllib.load(open(REPO / "data" / "brain" / "handmade.toml", "rb")).get(p, {})
    ok = lambda t: re.fullmatch(r"[A-Za-z0-9 ,.!?'-]+", t) and len(t.split()) >= 3  # noqa: E731
    fresh = [t for g in lines.values() for t in g if "{" not in t and ok(t) and t not in trained]
    rng = random.Random(11)
    fresh = rng.sample(fresh, min(30, len(fresh)))
    rows = [line.rstrip("\n").split("|", 1) for line in open(d / "metadata.csv")]
    train = rng.sample([r for r in rows if ok(r[1]) and len(r[1]) > 25 and " pe " not in r[1]], 20)
    return fresh, train


def export(ckpt: Path, out: Path):
    subprocess.run([str(PIPER_PY), "-m", "piper_tts.train.export_onnx", "--checkpoint", str(ckpt),
                    "--output-file", str(out)], check=True, capture_output=True, cwd=PIPER_PY.parents[2])


def speech_len(wav: np.ndarray) -> float:
    a = np.abs(wav) / max(1e-8, float(np.abs(wav).max()))
    loud = np.nonzero(a > 0.03)[0]
    return float(loud[-1] - loud[0]) if len(loud) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("persona")
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    from common import Embedder, Transcriber
    p = args.persona
    d = REPO / "data" / "piper" / p
    fresh, train = test_list(p)
    texts = fresh + [t for _, t in train]
    asr, emb = Transcriber(), Embedder()
    teacher = []
    for cid, _ in train:
        w, sr = sf.read(d / "wavs" / f"{cid}.wav")
        teacher.append((emb(w, sr), speech_len(w) / sr))
    centroid = np.mean([e for e, _ in teacher], axis=0)
    centroid /= np.linalg.norm(centroid)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        json.dump(texts, open(f"{tmp}/texts.json", "w"))
        for c in args.candidates:
            c = Path(c).resolve()
            onnx = c
            if c.suffix == ".ckpt":
                onnx = Path(tmp) / f"{c.stem}.onnx"
                export(c, onnx)
                cfg = d / f"{p}.onnx.json"
                (Path(str(onnx) + ".json")).write_text(cfg.read_text())  # same inference settings as live
            out = Path(tmp) / onnx.stem
            out.mkdir(exist_ok=True)
            subprocess.run([str(PIPER_PY), "-c", RENDER, str(onnx), f"{tmp}/texts.json", str(out)], check=True)
            refs, hyps, sims, speeds = [], [], [], []
            for i, t in enumerate(texts):
                w, sr = sf.read(out / f"{i}.wav")
                refs.append(norm(t))
                hyps.append(norm(asr(w, sr)))
                sims.append(float(emb(w, sr) @ centroid))
                if i >= len(fresh):
                    speeds.append(speech_len(w) / sr / teacher[i - len(fresh)][1])
            r = {"candidate": str(c), "wer": round(jiwer.wer(refs, hyps), 4),
                 "bad": sum(jiwer.wer(a, b) > 0.2 for a, b in zip(refs, hyps)), "n": len(texts),
                 "sim": round(float(np.mean(sims)), 4), "speed": round(float(np.median(speeds)), 3)}
            results.append(r)
            print(json.dumps(r), flush=True)
    best_wer = min(r["wer"] for r in results)
    best = max((r for r in results if r["wer"] <= best_wer + 0.01), key=lambda r: r["sim"])
    print("BEST", json.dumps(best))
    if args.json:
        Path(args.json).write_text(json.dumps({"results": results, "best": best}, indent=1))


if __name__ == "__main__":
    main()
