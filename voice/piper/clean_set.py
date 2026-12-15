"""Drop teacher clips whose words do not match their text, before Piper training.

Chatterbox sometimes garbles a line ("Done." comes out as other words). Piper then learns wrong
text-audio pairs and skips or mumbles words. This transcribes every clip with Whisper and writes
data/piper/PERSONA/metadata-clean.csv with only the clips that match (train_voice.sh uses it if present).

Run: cd voice/teacher && uv run ../piper/clean_set.py PERSONA [PERSONA ...] [--max-cer 0.1]
Transcripts are cached in data/piper/PERSONA/teacher_asr.json.
"""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
       "8": "eight", "9": "nine", "10": "ten"}


def norm(t: str) -> str:
    words = re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()
    return " ".join(NUM.get(w, w) for w in words)


def cer(ref: str, hyp: str) -> float:
    a, b = norm(ref).replace(" ", ""), norm(hyp).replace(" ", "")
    if not a:
        return 1.0
    return 1 - SequenceMatcher(None, a, b).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("personas", nargs="+")
    ap.add_argument("--max-cer", type=float, default=0.1)
    args = ap.parse_args()
    asr = None
    for p in args.personas:
        d = REPO / "data" / "piper" / p
        rows = [line.rstrip("\n").split("|", 1) for line in open(d / "metadata.csv")]
        cache_file = d / "teacher_asr.json"
        cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
        todo = [(c, t) for c, t in rows if c not in cache]
        if todo:
            if asr is None:
                import torch
                from transformers import pipeline
                asr = pipeline("automatic-speech-recognition", "openai/whisper-large-v3-turbo", device=0,
                               dtype=torch.float16)
            files = [str(d / "wavs" / f"{c}.wav") for c, _ in todo]
            for (c, t), r in zip(todo, asr(files, batch_size=32, generate_kwargs={"language": "en"})):
                cache[c] = [t, r["text"].strip()]
            cache_file.write_text(json.dumps(cache, indent=0, ensure_ascii=False))
        keep = [(c, t) for c, t in rows if cer(t, cache[c][1]) <= args.max_cer]
        with open(d / "metadata-clean.csv", "w") as f:
            for c, t in keep:
                f.write(f"{c}|{t}\n")
        print(f"{p}: kept {len(keep)}/{len(rows)} clips -> {d / 'metadata-clean.csv'}")


if __name__ == "__main__":
    main()
