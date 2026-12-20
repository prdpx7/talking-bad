"""Speech-to-text noise for training evenings: some user lines are spoken by a TTS voice, given room noise and a
TV-mic band limit, and transcribed by the live speech-to-text model. The model then trains on what the Pi would
really hear ("Ollie ithun, play it") while the gold action and reply stay the same.

Voices: multilingual Chatterbox in English mode, cloned from real household turns (data/turns, Whisper-labelled, 3-8 s), so the accent matches.
Turns a later recall question quotes stay clean (protected()).
A transcript that comes back empty, or more than 3 words longer than the line (Chatterbox sometimes babbles on
after Hinglish text), is not used: the line stays clean.

Output: the same evenings with "heard" on the chosen turns (train_onebrain.py gives the model "heard" if present).
Run (GPU, no other GPU job): cd voice/teacher && uv run noisy_turns.py --in evenings-focus-1220.jsonl
     --out evenings-focus-1220-noisy.jsonl [--frac 0.28]
Files are in data/brain.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "brain"
TURNS = REPO / "data" / "turns"
sys.path.insert(0, str(REPO / "voice" / "speech"))
from bench_real import Model  # noqa: E402


def references(n: int, rng: random.Random) -> list[str]:
    """Real household turns with a clean English label, 3-8 s long."""
    labels = json.loads((TURNS / "teacher.json").read_text())
    test = {json.loads(x)["clip"].removeprefix("data/turns/") for n in ("real", "hinglish", "live")
            for x in open(REPO / "data" / "testset" / f"{n}.jsonl")}
    out = []
    for clip, text in labels.items():
        p = TURNS / clip
        if clip in test or not p.exists() or not text.isascii() or len(text.split()) < 4:
            continue
        info = sf.info(p)
        if 3.0 <= info.duration <= 8.0:
            out.append(str(p))
    rng.shuffle(out)
    return out[:n]


RECALL = ("probe", "recall_last")


def protected(turns: list[dict]) -> set[int]:
    """Turns a later recall question quotes or needs word for word: facts, the greeting and the first lines ("what
    did I say first?"), and the turn just before any recall question ("what was my last question?"). Their speech
    stays clean, or the model would learn to quote words it never saw (one12e recall dropped, 20 Dec)."""
    keep = {i for i, t in enumerate(turns) if t.get("kind") in ("fact", "greet")}
    first = next((i for i, t in enumerate(turns) if t.get("kind") != "greet"), 0)
    keep |= {0, first}
    keep |= {i - 1 for i, t in enumerate(turns) if t.get("kind") in RECALL and i > 0}
    return keep


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    spec /= np.sqrt(np.maximum(np.arange(len(spec)), 1))
    x = np.fft.irfft(spec, n)
    return x / (np.abs(x).max() + 1e-9)


def room(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Room noise at 10-25 dB SNR, a TV-mic band (100 Hz - 6 kHz) and a random level."""
    t = torch.from_numpy(w).float()
    t = AF.highpass_biquad(t, 16000, 100.0)
    t = AF.lowpass_biquad(t, 16000, 6000.0)
    w = t.numpy()
    snr = rng.uniform(10, 25)
    noise = pink(len(w), rng) * 0.6 + rng.standard_normal(len(w)) * 0.1
    p_sig, p_noise = np.mean(w ** 2) + 1e-12, np.mean(noise ** 2) + 1e-12
    w = w + noise * np.sqrt(p_sig / (p_noise * 10 ** (snr / 10)))
    w = np.concatenate([np.zeros(int(16000 * rng.uniform(0.1, 0.4))), w, np.zeros(int(16000 * 0.3))])
    return (w / (np.abs(w).max() + 1e-9) * rng.uniform(0.2, 0.9)).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.28)
    ap.add_argument("--refs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stt", default=str(REPO / "data" / "speech" / "models" / "moon-20261214"))
    ap.add_argument("--keep", default="", help="also save the first 40 noisy wavs here, to listen to")
    ap.add_argument("--shard", default="0/1", help="k/n: do every n-th chosen line from k (run n at once on one GPU), "
                    "then --merge the n outputs")
    ap.add_argument("--merge", nargs="*", default=[], help="shard outputs to merge into --out (no speech work)")
    a = ap.parse_args()
    rng, nrng = random.Random(a.seed), np.random.default_rng(a.seed)
    evs = [json.loads(x) for x in open(DATA / a.inp)]
    guard = [protected(e["turns"]) for e in evs]
    picks = [(i, j) for i, e in enumerate(evs) for j, _ in enumerate(e["turns"])
             if rng.random() < a.frac and j not in guard[i]]
    if a.merge:
        for name in a.merge:
            for i, e in enumerate(json.loads(x) for x in open(DATA / name)):
                for j, t in enumerate(e["turns"]):
                    if t.get("heard"):
                        evs[i]["turns"][j]["heard"] = t["heard"]
        with open(DATA / a.out, "w") as f:
            f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in evs)
        print(f"merged {len(a.merge)} shards: {sum(1 for e in evs for t in e['turns'] if t.get('heard'))} heard lines")
        return 0
    k, n = map(int, a.shard.split("/"))
    rng = random.Random(a.seed * 1000 + k)  # each shard its own voices and noise
    nrng = np.random.default_rng(a.seed * 1000 + k)
    picks = picks[k::n]
    print(f"{len(evs)} evenings, {sum(len(e['turns']) for e in evs)} turns, {len(picks)} to speak", flush=True)

    from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # the cached Chatterbox; English mode
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    stt = Model(a.stt)
    refs = references(a.refs, rng)
    print(f"{len(refs)} reference voices", flush=True)
    keep = Path(a.keep) if a.keep else None
    if keep:
        keep.mkdir(parents=True, exist_ok=True)
    changed = same = empty = 0
    for k, (i, j) in enumerate(picks):
        t = evs[i]["turns"][j]
        if k % 25 == 0:  # a new voice now and then
            tts.prepare_conditionals(rng.choice(refs), exaggeration=rng.uniform(0.3, 0.6))
        with torch.no_grad():
            wav = tts.generate(t["user"], language_id="en", temperature=0.8, cfg_weight=0.5)
        w = AF.resample(wav.squeeze(0).cpu(), tts.sr, 16000).numpy()
        w = room(w, nrng)
        heard = stt(w).strip()
        if keep and k < 40:
            sf.write(keep / f"{k:03d}.wav", w, 16000)
            (keep / f"{k:03d}.txt").write_text(f"{t['user']}\n{heard}\n")
        if not heard or len(heard.split()) > len(t["user"].split()) + 3:
            empty += 1  # nothing heard, or Chatterbox babbled on after the line (a TTS artifact, not mic noise)
            continue
        t["heard"] = heard
        if heard.lower().strip(" .!?") == t["user"].lower().strip(" .!?"):
            same += 1
        else:
            changed += 1
        if k % 100 == 0:
            print(f"{k}/{len(picks)} {t['user']!r} -> {heard!r}", flush=True)
    with open(DATA / a.out, "w") as f:
        for e in evs:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"done: {changed} heard differently, {same} heard the same, {empty} empty or babble (left clean); wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
