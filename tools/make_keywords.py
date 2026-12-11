# /// script
# requires-python = ">=3.10"
# dependencies = ["sentencepiece"]
# ///
"""Build the offline keyword list for the TV app.

Reads android/assistant/kws/commands.txt and writes android/assistant/assets/kws/keywords.txt,
one line per phrase: BPE tokens, then @ACTION. The keyword spotter reports the @ label on a hit.

Usage: uv run tools/make_keywords.py
"""
from pathlib import Path

import sentencepiece as spm

ROOT = Path(__file__).resolve().parent.parent / "android" / "assistant"
MODEL = ROOT / "assets" / "kws"


def main():
    sp = spm.SentencePieceProcessor(model_file=str(MODEL / "bpe.model"))
    vocab = {line.split()[0] for line in (MODEL / "tokens.txt").read_text().splitlines()}
    out = []
    for line in (ROOT / "kws" / "commands.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        action, phrases = line.split("\t")
        for phrase in phrases.split("|"):
            tokens = sp.encode(phrase.strip().upper(), out_type=str)
            missing = [t for t in tokens if t not in vocab]
            if missing:
                raise SystemExit(f"{phrase}: tokens not in vocab: {missing}")
            out.append(f"{' '.join(tokens)} @{action}")
    (MODEL / "keywords.txt").write_text("\n".join(out) + "\n")
    print(f"wrote {len(out)} keywords to {MODEL / 'keywords.txt'}")


if __name__ == "__main__":
    main()
