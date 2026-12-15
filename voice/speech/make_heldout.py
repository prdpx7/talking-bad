"""Held-out Hinglish test clips for the speech-to-text gate: sentences never in data/speech/manifest.jsonl,
spoken by Chatterbox multilingual (Devanagari from data/speech/devanagari-cache.jsonl) in the reference voices,
augmented like a remote mic. Output: data/testset/hinglish/*.wav + data/testset/hinglish.jsonl {clip, text}.
Never add these clips or sentences to training.

Run: cd voice/teacher && uv run ../speech/make_heldout.py [--n 150]
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from make_corpus import OUT, REPO, SR, TEACHER, augment  # noqa: E402

HINGLISH = re.compile(r"\b(kar|karo|kam|badha|lagao|chala|khol|kholo|baar|neeche|upar|wapas|ruko|dikhao|batao|pe|kya|hai|do)\b", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    a = ap.parse_args()
    rng = random.Random(5)
    deva = {}
    for line in open(OUT / "devanagari-cache.jsonl"):
        r = json.loads(line)
        deva[r["in"]] = r["out"]
    used = {json.loads(x)["text"] for x in open(OUT / "manifest.jsonl")}
    texts = sorted(t for t in deva if t not in used and HINGLISH.search(t) and 2 <= len(t.split()) <= 12)
    rng.shuffle(texts)
    texts = texts[: a.n]
    out = REPO / "data" / "testset" / "hinglish"
    out.mkdir(parents=True, exist_ok=True)
    voices = sorted((OUT / "refs").glob("*.wav"))
    import librosa
    import torch
    sys.path.insert(0, str(TEACHER / "third_party" / "chatterbox-finetuning" / "src"))
    from chatterbox_.mtl_tts import ChatterboxMultilingualTTS
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    with open(REPO / "data" / "testset" / "hinglish.jsonl", "w") as f:
        for i, t in enumerate(texts):
            with torch.inference_mode():
                wav = tts.generate(deva[t], language_id="hi", audio_prompt_path=str(rng.choice(voices)),
                                   exaggeration=rng.uniform(0.3, 0.8), cfg_weight=rng.uniform(0.3, 0.6))
            x = librosa.resample(wav.squeeze().cpu().numpy(), orig_sr=tts.sr, target_sr=SR)
            if len(x) < 0.4 * SR or len(x) > 10 * SR:
                continue
            sf.write(out / f"h{i:03d}.wav", augment(x, rng), SR)
            f.write(json.dumps({"clip": f"data/testset/hinglish/h{i:03d}.wav", "text": t, "source": "hinglish-heldout"},
                               ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
