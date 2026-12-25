"""Builds a Hinglish speech corpus for fine-tuning speech-to-text. Target text is romanized Hinglish.

Sources (each optional, all written to one manifest):
- synthetic: command sentences (brain training data, gold set, household recordings) spoken by
  Chatterbox multilingual in many reference voices. Hindi words are written in Devanagari for the
  voice model (converted by the local LLM, cached); the target stays the romanized sentence.
- fleurs: real read Hindi speech from Google FLEURS (CC-BY 4.0), its Devanagari transcript
  romanized by the local LLM. Also the source of reference voices.
- household: the recorded commands in data/voice-samples, with several augmented copies each.
Every clip is 16 kHz mono and is augmented (speed, noise, room echo, band limit) to sound like a
remote mic in a living room.

Output: data/speech/corpus/*.wav and data/speech/manifest.jsonl ({audio, text, source, ...}).
Run (teacher environment):
  cd train && uv run stt/make_corpus.py --synthetic 3000 --fleurs 1500 --household-copies 20
Needs llama-server with a capable model on :8800 for the script conversion.
"""

import argparse
import csv
import json
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
TEACHER = REPO / "train" / "voice"  # Chatterbox code and its third_party checkout
OUT = REPO / "data" / "speech"
SR = 16000


# ---------- text ----------

def command_texts() -> list[str]:
    """Romanized commands: brain training utterances, gold set, household reference texts."""
    texts = set()
    train = REPO / "data" / "brain" / "train.jsonl"
    if train.exists():
        for line in open(train):
            texts.add(json.loads(line)["utterance"].strip())
    gold = REPO / "data" / "brain" / "gold.tsv"
    if gold.exists():
        for r in csv.reader(open(gold), delimiter="\t"):
            if r and not r[0].startswith("#"):
                texts.add(r[1].strip())
    for cases in (REPO / "data" / "voice-samples").glob("*/cases.tsv"):
        for r in csv.reader(open(cases), delimiter="\t"):
            if r and not r[0].startswith("#"):
                texts.add(r[5].strip())
    return sorted(t for t in texts if 1 <= len(t.split()) <= 14)


def llm(prompt: str, url: str) -> str:
    body = {"model": "brain", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{url}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip().splitlines()[0].strip().strip('"')


def cached_map(texts: list[str], cache: Path, make, workers: int = 6) -> dict:
    done = {}
    if cache.exists():
        for line in open(cache):
            r = json.loads(line)
            done[r["in"]] = r["out"]
    todo = [t for t in texts if t not in done]
    with open(cache, "a") as f, ThreadPoolExecutor(workers) as pool:
        for t, out in zip(todo, pool.map(make, todo)):
            done[t] = out
            f.write(json.dumps({"in": t, "out": out}, ensure_ascii=False) + "\n")
    return done


def to_devanagari(url: str):
    def make(t: str) -> str:
        try:
            return llm("Rewrite this Hinglish sentence for a Hindi text-to-speech voice: write the Hindi words in "
                       "Devanagari, keep English words, app names and person names in English letters. Same words, "
                       f"same order, nothing added. Output only the sentence.\n\n{t}", url)
        except Exception:  # noqa: BLE001
            return t
    return make


def to_roman(url: str):
    def make(t: str) -> str:
        try:
            return llm("Write this Hindi sentence in Latin letters the way people type Hinglish casually (for "
                       "example 'aap kaise ho', 'volume kam kar'). Keep English words in English. Same words, "
                       f"nothing added. Output only the sentence.\n\n{t}", url)
        except Exception:  # noqa: BLE001
            return ""
    return make


# ---------- audio ----------

def augment(x: np.ndarray, rng: random.Random) -> np.ndarray:
    """Speed change, room echo, band limit, noise and level, like a remote mic in a living room."""
    import librosa
    from scipy.signal import butter, fftconvolve, sosfilt
    x = x.astype(np.float32)
    if rng.random() < 0.7:
        rate = rng.uniform(0.9, 1.12)
        x = librosa.resample(x, orig_sr=SR, target_sr=int(SR / rate))
    if rng.random() < 0.6:
        t60 = rng.uniform(0.15, 0.6)
        n = int(SR * t60)
        ir = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
        ir[0] = 1.0
        x = fftconvolve(x, ir / np.abs(ir).sum() * 4)[: len(x)]
    lo, hi = rng.uniform(80, 250), rng.uniform(3800, 7600)
    x = sosfilt(butter(4, [lo, hi], btype="band", fs=SR, output="sos"), x)
    if rng.random() < 0.8:
        snr = rng.uniform(8, 30)
        noise = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(x))
        if rng.random() < 0.5:  # pink-ish noise
            noise = np.cumsum(noise)
            noise -= np.convolve(noise, np.ones(400) / 400, mode="same")
        p = np.mean(x ** 2) + 1e-9
        x = x + noise * np.sqrt(p / (10 ** (snr / 10)) / (np.mean(noise ** 2) + 1e-9))
    x = x / (np.abs(x).max() + 1e-6) * rng.uniform(0.2, 0.9)
    return x.astype(np.float32)


def fleurs(n: int, refs: int, rng: random.Random):
    """Up to n Hindi FLEURS clips (audio at 16 kHz, Devanagari text) and refs reference voices (one per speaker)."""
    from datasets import load_dataset
    ds = load_dataset("google/fleurs", "hi_in", split="train", streaming=True, trust_remote_code=True)
    clips, voices, seen = [], [], set()
    for ex in ds:
        a = np.asarray(ex["audio"]["array"], dtype=np.float32)
        sr = ex["audio"]["sampling_rate"]
        if sr != SR:
            import librosa
            a = librosa.resample(a, orig_sr=sr, target_sr=SR)
        spk = (ex.get("gender"), ex.get("id"))
        if len(voices) < refs and ex.get("gender") is not None and len(a) > 6 * SR and spk not in seen:
            seen.add(spk)
            voices.append(a[: 10 * SR])
        if len(clips) < n:
            clips.append((a, ex["transcription"] if "transcription" in ex else ex["raw_transcription"]))
        if len(clips) >= n and len(voices) >= refs:
            break
    return clips, voices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=3000, help="synthetic command clips")
    ap.add_argument("--fleurs", type=int, default=1500, help="real Hindi FLEURS clips")
    ap.add_argument("--household-copies", type=int, default=20, help="augmented copies per household clip")
    ap.add_argument("--refs", type=int, default=40, help="reference voices from FLEURS")
    ap.add_argument("--llm", default="http://127.0.0.1:8800/v1")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    (OUT / "corpus").mkdir(parents=True, exist_ok=True)
    (OUT / "refs").mkdir(parents=True, exist_ok=True)
    manifest = open(OUT / "manifest.jsonl", "a")

    def write(audio: np.ndarray, text: str, source: str, **extra):
        name = f"{source}-{rng.randrange(1 << 40):010x}.wav"
        sf.write(OUT / "corpus" / name, audio, SR)
        manifest.write(json.dumps({"audio": f"corpus/{name}", "text": text, "source": source, **extra},
                                  ensure_ascii=False) + "\n")
        manifest.flush()

    # Household: the most valuable clips, many augmented copies; the clean original is kept too.
    sys.path.insert(0, str(TEACHER))
    import eval_voice
    for rec_dir in sorted((REPO / "data" / "voice-samples").glob("*/cases.tsv")):
        rec = rec_dir.parent.name
        for c in eval_voice.load_cases(rec):
            a = eval_voice.case_audio(rec, c["segs"])
            write(a, c["said"], "household", rec=rec)
            for _ in range(args.household_copies):
                write(augment(a, rng), c["said"], "household-aug", rec=rec)
    print("household done", flush=True)

    # FLEURS: real Hindi speech and reference voices.
    voices = sorted((OUT / "refs").glob("*.wav"))
    if args.fleurs or len(voices) < args.refs:
        clips, new_voices = fleurs(args.fleurs, args.refs - len(voices), rng)
        for i, v in enumerate(new_voices):
            sf.write(OUT / "refs" / f"fleurs-{len(voices) + i:03d}.wav", v, SR)
        roman = cached_map([t for _, t in clips], OUT / "roman-cache.jsonl", to_roman(args.llm))
        for a, t in clips:
            if roman.get(t):
                write(augment(a, rng) if rng.random() < 0.5 else a, roman[t], "fleurs", devanagari=t)
        voices = sorted((OUT / "refs").glob("*.wav"))
        print(f"fleurs done: {len(clips)} clips, {len(voices)} voices", flush=True)

    # Synthetic commands in many voices.
    if args.synthetic:
        import librosa
        import torch
        sys.path.insert(0, str(TEACHER / "third_party" / "chatterbox-finetuning" / "src"))
        from chatterbox_.mtl_tts import ChatterboxMultilingualTTS
        texts = command_texts()
        rng.shuffle(texts)
        texts = texts[: args.synthetic]
        deva = cached_map(texts, OUT / "devanagari-cache.jsonl", to_devanagari(args.llm))
        tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        for i, t in enumerate(texts):
            ref = rng.choice(voices) if voices else None
            with torch.inference_mode():
                wav = tts.generate(deva.get(t) or t, language_id="hi", audio_prompt_path=str(ref) if ref else None,
                                   exaggeration=rng.uniform(0.3, 0.8), cfg_weight=rng.uniform(0.3, 0.6))
            a = librosa.resample(wav.squeeze().cpu().numpy(), orig_sr=tts.sr, target_sr=SR)
            write(augment(a, rng), t, "synthetic", tts_text=deva.get(t), ref=ref.name if ref else "")
            if i % 100 == 0:
                print(f"synthetic {i}/{len(texts)}", flush=True)
    manifest.close()
    print("done:", sum(1 for _ in open(OUT / "manifest.jsonl")), "clips in", OUT / "manifest.jsonl")


if __name__ == "__main__":
    main()
