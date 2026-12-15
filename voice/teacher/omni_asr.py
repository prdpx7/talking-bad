"""Qwen2.5-Omni as a teacher transcriber for code-mixed (Hinglish) TV commands: Whisper translates Hindi into
English, Omni can be told to keep the words as spoken, in Roman letters.

Run: cd voice/teacher && uv run omni_asr.py [--model Qwen/Qwen2.5-Omni-7B] CLIP.wav ...  (prints file<TAB>text)
"""
import argparse
import os
import sys
import tomllib
from pathlib import Path

import soundfile as sf
import torch

PROMPT = ("Transcribe this voice command to a TV word for word, exactly as spoken. The speaker mixes English and "
          "Hindi. Write Hindi words in Roman letters as they sound (Hinglish, e.g. 'volume kam karo'); never "
          "translate. Names that may be said: {names}, Netflix, JioHotstar, YouTube, Prime Video. Output only the "
          "transcript.").format(names=", ".join(
    tomllib.load(open(Path(__file__).resolve().parents[2] / "data" / "personas.toml", "rb")).get("speech_names", [])))


class Omni:
    def __init__(self, model="Qwen/Qwen2.5-Omni-7B"):
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
        self.proc = Qwen2_5OmniProcessor.from_pretrained(model)
        self.m = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16,
                                                                             device_map="cuda").eval()

    @torch.no_grad()
    def __call__(self, wav, sr) -> str:
        import librosa
        if wav.ndim > 1:
            wav = wav.mean(1)
        if sr != 16000:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        conv = [{"role": "system", "content": [{"type": "text", "text": "You are a precise speech transcriber."}]},
                {"role": "user", "content": [{"type": "audio", "audio": "clip"}, {"type": "text", "text": PROMPT}]}]
        text = self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inp = self.proc(text=text, audio=[wav], return_tensors="pt", padding=True).to("cuda")
        inp = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v) for k, v in inp.items()}
        out = self.m.generate(**inp, max_new_tokens=60, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    asr = Omni(a.model)
    for c in a.clips:
        w, sr = sf.read(c, dtype="float32")
        print(f"{os.path.basename(c)}\t{asr(w, sr)}", flush=True)
