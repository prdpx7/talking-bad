"""Zero-shot Hindi and Hinglish in a character's voice, with the multilingual Chatterbox model.

Usage: uv run hindi_test.py CHARACTER [--samples 2]

The characters only speak English in the source, so the voice comes from the English
reference clip (reference-excited, see pick_reference.py). Three ways to write the same idea:
  hi     Hindi in Devanagari, language "hi"
  mix    Hinglish: Hindi words in Devanagari, English words in Latin script, language "hi"
  roman  Hinglish all in Latin script, language "en" (what a user types)
Line k of each set says the same thing, so the review page shows them side by side.

Prints voice similarity to held-out real clips and what Whisper heard. Judge by ear: Whisper
writes Hindi in Devanagari and English words either way, so word error rate is not useful.
Writes data/teacher-samples/<character>/<set>_<k>_<n>.wav.
"""

import argparse

import numpy as np
import soundfile as sf
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

from common import SAMPLES, STYLES, Embedder, build_reference, held_out, save_texts

LINES = {
    "hi": ("hi", [
        "नेटफ्लिक्स खोल दिया है, अब आराम से देखो।",
        "आवाज़ बीस पर है, और तेज़ करूँ?",
        "तीन एपिसोड मिले हैं, पहला चला रहा हूँ।",
        "यूट्यूब पर कुछ नहीं मिला, एक बार फिर से बोलो।",
    ]),
    "mix": ("hi", [
        "Yo, Netflix चालू हो गया, अब आराम से देख!",
        "Volume बीस पे है, ज़्यादा loud तो नहीं?",
        "तीन episodes मिले हैं, पहला play कर रहा हूँ।",
        "अरे यार, YouTube पे कुछ नहीं मिला, फिर से बोल ना।",
    ]),
    "roman": ("en", [
        "Yo, Netflix chalu ho gaya, ab aaram se dekh!",
        "Volume bees pe hai, zyada loud toh nahi?",
        "Teen episodes mile hain, pehla play kar raha hoon.",
        "Arre yaar, YouTube pe kuch nahi mila, phir se bol na.",
    ]),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("character")
    ap.add_argument("--samples", type=int, default=2)
    args = ap.parse_args()
    name = args.character

    embed = Embedder()
    reference, used = build_reference(name, "excited", embed)
    centroid, _ = held_out(embed, name, used)
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    from transformers import pipeline
    import torch
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                   torch_dtype=torch.float16, device="cuda")

    save_texts(name, "hindi", [" | ".join(LINES[s][1][k] for s in LINES) for k in range(len(LINES["hi"][1]))])
    for label, (lang, lines) in LINES.items():
        sims = []
        for k, text in enumerate(lines, 1):
            for n in range(1, args.samples + 1):
                wav = tts.generate(text, language_id=lang, audio_prompt_path=str(reference),
                                   **STYLES["excited"]["settings"]).squeeze().cpu().numpy()
                sf.write(SAMPLES / name / f"{label}_{k}_{n}.wav", wav, tts.sr)
                sims.append(float(embed(wav, tts.sr) @ centroid))
                heard = asr({"raw": wav.astype(np.float32), "sampling_rate": tts.sr})["text"].strip()
                print(f"  {label}_{k}_{n}: sim {sims[-1]:.3f}  heard: {heard}", flush=True)
        line = f"{name} {label} ({lang}): similarity {np.mean(sims):.3f}, {len(sims)} samples"
        print(line, flush=True)
        with open(SAMPLES / name / "scores.txt", "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
