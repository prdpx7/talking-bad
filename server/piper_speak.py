"""Speak text with a trained Piper voice the way it was trained: the whole line as one utterance.

Piper normally speaks each sentence on its own. Our voices were trained on whole lines, so a short last
sentence ("What do you need?") alone often came out garbled. Joining the sentences and lowering the noise
halved the word errors in a Whisper check (2026-12-12).

CLI (for listen pages): python piper_speak.py VOICE.onnx OUT.wav < text
"""

import io
import sys
import wave

import numpy as np

NOISE = 0.4    # generator noise (Piper default 0.667)
NOISE_W = 0.4  # phoneme length noise (Piper default 0.8)


def speak(voice, text: str) -> bytes:
    from piper_tts import SynthesisConfig
    sentences = [s for s in voice.phonemize(text) if s]
    if not sentences:
        return b""
    phonemes = [ph for i, s in enumerate(sentences) for ph in ([" "] if i else []) + s]
    audio = voice.phoneme_ids_to_audio(voice.phonemes_to_ids(phonemes),
                                       SynthesisConfig(noise_scale=NOISE, noise_w_scale=NOISE_W))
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
