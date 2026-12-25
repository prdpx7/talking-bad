"""Set a trained voice's speaking speed to match its teacher clips.

Our Piper voices speak 5-10% faster than the Chatterbox clips they learned from. This finds the length_scale
where the median speech length is 96% of the teacher on 40 training lines (fully matching, 1.0, cost word
accuracy in a Whisper check; 0.96 did not) and writes it to PERSONA.onnx.json
(inference.length_scale), which Piper uses by default (server/piper_speak.py leaves length to the config).

Run: $PIPER_DIR/.venv/bin/python train/voice/match_speed.py PERSONA [TARGET=0.96]
"""

import json
import random
import sys
import wave
from pathlib import Path

import numpy as np
from piper_tts import PiperVoice, SynthesisConfig

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "server"))
from piper_speak import NOISE, NOISE_W  # noqa: E402


def span(a: np.ndarray, hop: int = 220, thr: float = 0.03) -> int:
    a = np.abs(a) / max(1e-8, float(np.abs(a).max()))
    loud = [i for i in range(0, len(a), hop) if a[i:i + hop].max() > thr]
    return loud[-1] - loud[0] if loud else 0


def main():
    p = sys.argv[1]
    target = float(sys.argv[2]) if len(sys.argv) > 2 else 0.96
    d = REPO / "data" / "piper" / p
    voice = PiperVoice.load(str(d / f"{p}.onnx"))
    meta = d / "metadata-clean.csv" if (d / "metadata-clean.csv").exists() else d / "metadata.csv"
    rows = [line.rstrip("\n").split("|", 1) for line in open(meta)]
    random.seed(5)
    sample = random.sample([r for r in rows if len(r[1]) > 25], 40)
    teacher = []
    for cid, _ in sample:
        with wave.open(str(d / "wavs" / f"{cid}.wav")) as w:
            teacher.append(span(np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float)))

    def ratio(ls: float) -> float:
        out = []
        for (_, text), t in zip(sample, teacher):
            sents = [s for s in voice.phonemize(text) if s]
            ph = [x for i, s in enumerate(sents) for x in ([" "] if i else []) + s]
            a = voice.phoneme_ids_to_audio(voice.phonemes_to_ids(ph),
                                           SynthesisConfig(length_scale=ls, noise_scale=NOISE, noise_w_scale=NOISE_W))
            out.append(span(a) / t)
        return float(np.median(out))

    lo, hi = 1.0, 1.5
    if ratio(lo) >= target:
        best = lo
    else:
        for _ in range(6):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ratio(mid) < target else (lo, mid)
        best = round((lo + hi) / 2, 3)
    cfg_path = d / f"{p}.onnx.json"
    cfg = json.loads(cfg_path.read_text())
    cfg.setdefault("inference", {})["length_scale"] = best
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print(f"{p}: length_scale {best} (speed ratio {ratio(best):.3f}) -> {cfg_path}")


if __name__ == "__main__":
    main()
