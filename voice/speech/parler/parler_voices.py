"""Adds Indic Parler-TTS clips of the command sentences to the speech corpus (more natural Indian voices).

Reads the command sentences and their Devanagari versions from make_corpus.py's cache
(data/speech/devanagari-cache.jsonl; run make_corpus.py first), speaks each with a random speaker
description, augments it like a remote mic, and appends to data/speech/manifest.jsonl with
source "parler". The target text stays the romanized sentence.

Run: cd voice/speech/parler && uv run parler_voices.py --n 2000
Needs access to the gated model ai4bharat/indic-parler-tts (download with `hf download`).
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data" / "speech"
sys.path.insert(0, str(REPO / "voice" / "speech"))
from make_corpus import SR, augment  # noqa: E402

SPEAKERS = ["Rohit", "Divya", "Aman", "Rani", "Sunita", "Karan"]  # Hindi voices named on the model card
PACE = ["slowly", "at a moderate pace", "quickly", "at a slightly fast pace"]
PITCH = ["a low-pitched", "a moderate-pitched", "a high-pitched", "a slightly deep"]
ROOM = ["in a close-sounding room with clear audio", "in a slightly distant room with some echo",
        "with a little background noise", "in a living room with a TV playing softly"]


def description(rng: random.Random) -> str:
    if rng.random() < 0.6:
        return f"{rng.choice(SPEAKERS)} speaks {rng.choice(PACE)} with {rng.choice(PITCH)} voice {rng.choice(ROOM)}."
    gender = rng.choice(["male", "female"])
    return (f"A {gender} speaker with {rng.choice(PITCH)} voice and an Indian accent speaks {rng.choice(PACE)} "
            f"{rng.choice(ROOM)}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    import librosa

    cache = OUT / "devanagari-cache.jsonl"
    pairs = [json.loads(x) for x in open(cache)]
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    pairs = pairs[: args.n]

    name = "ai4bharat/indic-parler-tts"
    model = ParlerTTSForConditionalGeneration.from_pretrained(name, torch_dtype=torch.bfloat16).to("cuda")
    tok = AutoTokenizer.from_pretrained(name)
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    (OUT / "corpus").mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.jsonl", "a") as manifest:
        for i, p in enumerate(pairs):
            desc = description(rng)
            d = desc_tok(desc, return_tensors="pt").to("cuda")
            t = tok(p["out"] or p["in"], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                audio = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                       prompt_input_ids=t.input_ids, prompt_attention_mask=t.attention_mask)
            a = audio.float().cpu().numpy().squeeze()
            if a.size < SR // 4:
                continue
            a = librosa.resample(a, orig_sr=model.config.sampling_rate, target_sr=SR)
            file = f"parler-{rng.randrange(1 << 40):010x}.wav"
            sf.write(OUT / "corpus" / file, augment(a, rng), SR)
            manifest.write(json.dumps({"audio": f"corpus/{file}", "text": p["in"], "source": "parler",
                                       "tts_text": p["out"], "voice": desc}, ensure_ascii=False) + "\n")
            manifest.flush()
            if i % 100 == 0:
                print(f"parler {i}/{len(pairs)}", flush=True)


if __name__ == "__main__":
    main()
