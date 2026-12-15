"""Adds speech clips shaped like real use to the speech-to-text corpus (data/speech/manifest.jsonl).

Measured on the real test set (data/testset/real.jsonl): most failures are the persona name at the start
("Hey NAME" heard as unrelated words) and titles, in mostly English sentences. The first corpus (make_corpus.py)
was mostly Hindi commands with bare names. This one: English sentences from the brain training utterances
and "play TITLE" lines, 60% led by a call name the way people say it ("Hey NAME,", "Yo NAME,"), spoken
by Chatterbox in English with Indian reference voices (data/speech/refs), augmented like a remote mic.

Local words come from VOCAB (default data/collect/vocab.toml: titles, [callnames]).
Run: cd voice/teacher && uv run ../speech/make_realuse.py --n 3000
"""
import argparse
import glob
import json
import random
import re
import sys
import tomllib
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from make_corpus import OUT, SR, TEACHER, augment  # noqa: E402

HINDI = re.compile(r"\b(bhai|yaar|kya|hai|haan|nahi|karo|kar|chalo|accha|achha|theek|lagao|chala|kholo|khol|dekho|"
                   r"bolo|aur|toh|ji|bas|abhi|kam|badha|badhao|pe|par|mein|ka|ki|ke|do|wala|jao|batao|sunao|chahiye|"
                   r"dikhao|dhundo|dhoondo|band|kuch|koi|naya|mujhe|mera|mere|hain|ho|raha|rahi|baar|jaldi|thoda|diya|bholao|"
                   r"wapas|chup|bata|sun|dekh|chahta|chahti|kitna|kitne|kaise|kab|kaun|kahan|yeh|woh|hum|tum|aap)\b", re.I)
PLAY = ["play {t}", "play {t} on Netflix", "play {t} on JioHotstar", "play {t} on Prime", "put on {t}",
        "I want to watch {t}", "search {t}", "{t}", "can you play {t}", "open {t}", "play {t} trailer"]


def bodies(names: set[str]) -> list[str]:
    out = set()
    for f in glob.glob(str(REPO / "data" / "brain" / "train*.jsonl")):
        for line in open(f):
            try:
                u = json.loads(line).get("utterance", "").strip()
            except ValueError:
                continue
            if not u or len(u.split()) > 14 or HINDI.search(u):
                continue
            words = u.split()
            while words and words[0].strip(",").lower() in names | {"hey", "yo", "hi", "ok", "okay"}:
                words = words[1:]  # the call name is added below, in the forms people use
            if words:
                out.add(" ".join(words))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--vocab", type=Path, default=REPO / "data" / "collect" / "vocab.toml")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    v = tomllib.loads(a.vocab.read_text())
    calls = [c for forms in v["callnames"].values() for c in forms]
    names = {w.lower() for c in calls for w in c.split()}
    body = bodies(names)
    print(len(body), "English bodies,", len(v["titles"]), "titles", flush=True)

    texts = []
    for _ in range(a.n):
        b = rng.choice(PLAY).format(t=rng.choice(v["titles"])) if rng.random() < 0.35 else rng.choice(body)
        if rng.random() < 0.6:
            c = rng.choice(calls)
            b = f"{c}, {b[0].lower() + b[1:]}" if rng.random() < 0.7 else f"{c} {b[0].lower() + b[1:]}"
        texts.append(b[0].upper() + b[1:])

    voices = sorted((OUT / "refs").glob("*.wav"))
    import librosa
    import torch
    sys.path.insert(0, str(TEACHER / "third_party" / "chatterbox-finetuning" / "src"))
    from chatterbox_.mtl_tts import ChatterboxMultilingualTTS
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    with open(OUT / "manifest.jsonl", "a") as man:
        for i, t in enumerate(texts):
            ref = rng.choice(voices)
            with torch.inference_mode():
                wav = tts.generate(t, language_id="en", audio_prompt_path=str(ref),
                                   exaggeration=rng.uniform(0.3, 0.8), cfg_weight=rng.uniform(0.3, 0.6))
            x = librosa.resample(wav.squeeze().cpu().numpy(), orig_sr=tts.sr, target_sr=SR)
            if len(x) < 0.4 * SR or len(x) > 10 * SR:
                continue
            name = f"realuse-{rng.randrange(1 << 40):010x}.wav"
            sf.write(OUT / "corpus" / name, augment(x, rng) if rng.random() < 0.8 else x.astype(np.float32), SR)
            man.write(json.dumps({"audio": f"corpus/{name}", "text": t, "source": "realuse", "ref": ref.name},
                                 ensure_ascii=False) + "\n")
            man.flush()
            if i % 200 == 0:
                print(f"realuse {i}/{len(texts)}", flush=True)


if __name__ == "__main__":
    main()
