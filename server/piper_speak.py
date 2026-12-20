"""Speak text with a trained Piper voice the way it was trained: the whole line as one utterance.

Piper normally speaks each sentence on its own. Our voices were trained on whole lines, so a short last
sentence ("What do you need?") alone often came out garbled. Joining the sentences and lowering the noise
halved the word errors in a Whisper check (2026-12-12).

Short lines still came out rushed: "Good evening. What do you need?" took 1.1 s (5.4 words/s) on 20 Dec, while
the character's real recorded lines run at ~2.1 words/s and longer Piper lines at ~2.9. A render faster than
MAX_WPS is rendered again, slowed toward TARGET_WPS. The voice follows length_scale only partly (3.0 made that
line 1.7 times longer), so up to two more passes scale it by what is still missing, capped at MAX_STRETCH.

CLI (for listen pages): python piper_speak.py VOICE.onnx OUT.wav < text
"""

import io
import re
import sys
import wave

import numpy as np

NOISE = 0.4    # generator noise (Piper default 0.667)
NOISE_W = 0.4  # phoneme length noise (Piper default 0.8)
MAX_WPS = 3.2      # words per second above which a line sounds rushed
TARGET_WPS = 2.8   # pace to slow a rushed line to (longer Piper lines run at about this)
MAX_STRETCH = 2.6  # length_scale cap: beyond it the voice drawls


def speak(voice, text: str) -> bytes:
    from piper_tts import SynthesisConfig
    sentences = [s for s in voice.phonemize(text) if s]
    if not sentences:
        return b""
    phonemes = [ph for i, s in enumerate(sentences) for ph in ([" "] if i else []) + s]
    ids = voice.phonemes_to_ids(phonemes)
    audio = voice.phoneme_ids_to_audio(ids, SynthesisConfig(noise_scale=NOISE, noise_w_scale=NOISE_W))
    words = len(re.findall(r"[A-Za-z0-9']+", text))
    scale = 1.0
    for _ in range(3):  # a short line squeezed together: say it again, slower, until it is at a natural pace
        wps = words / max(1e-3, len(audio) / voice.config.sample_rate)
        if words < 2 or wps <= MAX_WPS or scale >= MAX_STRETCH:
            break
        scale = min(MAX_STRETCH, scale * wps / TARGET_WPS)
        audio = voice.phoneme_ids_to_audio(ids, SynthesisConfig(length_scale=scale, noise_scale=NOISE,
                                                                noise_w_scale=NOISE_W))
    audio = audio / max(1e-8, float(np.abs(audio).max()))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(voice.config.sample_rate)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


if __name__ == "__main__":
    from piper_tts import PiperVoice
    open(sys.argv[2], "wb").write(speak(PiperVoice.load(sys.argv[1]), sys.stdin.read().strip()))
