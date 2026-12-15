"""Builds a Piper training set per persona: in-character sentences spoken by the persona's cloned voice.

Piper is fast enough for a Pi but has no voice cloning, so each persona gets its own Piper voice, trained
on Chatterbox output (distillation). Sentences: the persona's replies in data/brain/train.jsonl, plus its
prepared lines, then the other brain files (and sentences of personas that share the voice), then the
CMU ARCTIC prompts (data/piper/arctic.txt, downloaded from festvox.org/cmu_arctic/cmuarctic.data).

Run: cd voice/teacher && uv run make_piper_set.py --n 1200 [--persona NAME]
Output: data/piper/<persona>/wavs/<id>.wav (22.05 kHz mono) and metadata.csv (id|text, LJSpeech style).
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import live_server as ls  # noqa: E402
from brain import load_personas  # noqa: E402

OUT = ls.REPO / "data" / "piper"


# Personas that speak with another persona's Piper voice lend it their sentences (more data for that voice).
def shares_voice(cfg: dict, pid: str) -> list[str]:
    mine = cfg["persona"][pid].get("piper")
    return [p for p, c in cfg["persona"].items() if p != pid and mine and c.get("piper") == mine]


def says(path: Path, pids: set) -> set:
    seen = set()
    for line in open(path):
        r = json.loads(line)
        if r.get("persona") not in pids:
            continue
        try:
            say = (json.loads(r["assistant"]).get("say") or "").strip()
        except ValueError:
            continue
        if 2 <= len(say.split()) <= 20 and re.fullmatch(r"[A-Za-z0-9 ,.!?'-]+", say):
            seen.add(say)
    return seen


def sentences(pid: str, p: dict, n: int) -> list[str]:
    # First train.jsonl in a fixed order (keeps the ids of sets built before), then the other brain files.
    brain_dir = ls.REPO / "data" / "brain"
    pids = {pid, *shares_voice(load_personas(), pid)}
    first = sorted(says(brain_dir / "train.jsonl", {pid}))
    random.Random(7).shuffle(first)
    more = set()
    for f in sorted(brain_dir.glob("train-*.jsonl")):
        more |= says(f, pids)
    more |= says(brain_dir / "train.jsonl", pids)
    more = sorted(more - set(first))
    random.Random(8).shuffle(more)
    # Last: CMU ARCTIC prompts (data/piper/arctic.txt, phonetically balanced) for sounds the persona lines miss.
    arctic = ls.REPO / "data" / "piper" / "arctic.txt"
    extra = arctic.read_text().splitlines() if arctic.exists() else []
    lines = [x for v in p.get("lines", {}).values() for x in v if "{" not in x]
    return list(dict.fromkeys(lines + first + more + extra))[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--persona", default="")
    args = ap.parse_args()
    cfg = load_personas()
    voices = ls.Voices(cfg["persona"])
    import librosa
    for pid, p in cfg["persona"].items():
        if args.persona and pid != args.persona:
            continue
        d = OUT / pid / "wavs"
        d.mkdir(parents=True, exist_ok=True)
        meta = OUT / pid / "metadata.csv"
        done = {l.split("|")[0] for l in meta.read_text().splitlines()} if meta.exists() else set()
        todo = sentences(pid, p, args.n)
        print(pid, len(todo), "sentences,", len(done), "done", flush=True)
        with open(meta, "a") as f:
            for i, text in enumerate(todo):
                uid = f"{pid}{i:05d}"
                if uid in done:
                    continue
                key, conds = voices.conds[pid]
                engine = voices.engines[key]
                engine.conds = conds
                wav = engine.generate(text=text, **voices.settings(pid)).squeeze().cpu().numpy()
                wav = librosa.resample(wav, orig_sr=engine.sr, target_sr=22050)
                _, (start, end) = librosa.effects.trim(wav, top_db=35)
                wav = wav[max(0, start - 1100):end + 2200]  # keep 50 ms before, 100 ms after: soft last sounds
                if len(wav) < 22050 * 0.4 or len(wav) > 22050 * 12:  # failed or runaway take
                    continue
                import soundfile as sf
                sf.write(d / f"{uid}.wav", (np.clip(wav, -1, 1) * 0.95).astype(np.float32), 22050, subtype="PCM_16")
                f.write(f"{uid}|{text}\n")
                f.flush()
                if i % 100 == 0:
                    print(f"  {pid} {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
