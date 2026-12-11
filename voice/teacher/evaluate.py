"""Score a Chatterbox setup for one character: voice similarity and intelligibility.

Usage:
  uv run evaluate.py CHARACTER            base English model, zero-shot from the reference
  uv run evaluate.py CHARACTER --tuned    with the LoRA adapter from finetune.py

Options:
  --adapter DIR   use this LoRA adapter instead of the one finetune.py wrote (implies --tuned)
  --label NAME    file and score label (default: base or tuned)
  --samples N     generations per sentence (default 3); scores are averaged over all of them
  --style S       calm or excited (default excited): test sentences, settings, reference clips.
                  data/characters.toml can set `<style>_sentences` per character.
  --exaggeration X, --cfg X   override the style's Chatterbox settings

Speaks the style's test sentences (common.STYLES) with the character's reference clip, then:
  similarity  ECAPA cosine to the centroid of held-out real clips (real clips score ~0.66)
  wer         word error rate of Whisper large-v3-turbo on the output (0 = every word right)
  rhythm      distance of speech rate and pitch movement from the character's real clips of
              that style, in robust standard deviations (0 = typical for the character)

Writes data/teacher-samples/<character>/<label>_<style>_<n>[_<s>].wav and appends to scores.txt.
"""

import argparse
import os
import sys

import numpy as np
import soundfile as sf

from common import (MODELS, RUNS, SAMPLES, STYLES, Embedder, Transcriber, build_reference, character_sentences,
                    held_out, rhythm, rhythm_distance, rhythm_target, save_texts, wer)

TOOLKIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "chatterbox-finetuning")


def load_engine(name: str, adapter: str | None):
    sys.path.insert(0, TOOLKIT)
    cwd = os.getcwd()
    os.chdir(TOOLKIT)
    try:
        import inference as toolkit  # the toolkit's inference.py; reads settings from module globals
        from src.chatterbox_.tts import ChatterboxTTS
        toolkit.IS_TURBO = False
        toolkit.MODE_NAME = "CHATTERBOX-TTS"
        toolkit.BASE_MODEL_DIR = str(MODELS / "chatterbox-base")
        toolkit.cfg.is_turbo, toolkit.cfg.new_vocab_size = False, 2454
        if adapter is None:
            return ChatterboxTTS.from_local(toolkit.BASE_MODEL_DIR, device="cuda")
        toolkit.LORA_CHECKPOINT_PATH = adapter
        return toolkit.load_finetuned_engine_lora("cuda")
    finally:
        os.chdir(cwd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("character")
    ap.add_argument("--tuned", action="store_true", help="use the fine-tuned LoRA adapter")
    ap.add_argument("--adapter", help="LoRA adapter directory (implies --tuned)")
    ap.add_argument("--label", help="label for files and scores")
    ap.add_argument("--samples", type=int, default=3, help="generations per sentence")
    ap.add_argument("--style", choices=sorted(STYLES), default="excited")
    ap.add_argument("--exaggeration", type=float)
    ap.add_argument("--cfg", type=float)
    ap.add_argument("--no-files", action="store_true", help="score only: write no audio and no scores.txt line")
    args = ap.parse_args()
    name = args.character
    adapter = args.adapter or (str(RUNS / name / "output" / "new_lang_adapter") if args.tuned else None)
    label = args.label or ("base" if adapter is None else "tuned")

    style = STYLES[args.style]
    settings = dict(style["settings"])
    if args.exaggeration is not None:
        settings["exaggeration"] = args.exaggeration
    if args.cfg is not None:
        settings["cfg_weight"] = args.cfg
    embed = Embedder()
    reference, used = build_reference(name, args.style, embed)
    centroid, real = held_out(embed, name, used)
    engine = load_engine(name, os.path.abspath(adapter) if adapter else None)
    transcribe = Transcriber()

    sims, wers, rhy = [], [], []
    target = rhythm_target(name, args.style)
    sentences = character_sentences(name, args.style) or style["sentences"]
    if not args.no_files:
        save_texts(name, args.style, sentences)
    for k, text in enumerate(sentences, 1):
        for n in range(1, args.samples + 1):
            wav = engine.generate(text=text, audio_prompt_path=str(reference), **settings).squeeze().cpu().numpy()
            tag = f"{label}_{args.style}_{k}" + (f"_{n}" if args.samples > 1 else "")
            if not args.no_files:
                sf.write(SAMPLES / name / f"{tag}.wav", wav, engine.sr)
            sims.append(float(embed(wav, engine.sr) @ centroid))
            heard = transcribe(wav, engine.sr)
            wers.append(wer(text, heard))
            rhy.append(rhythm_distance(*rhythm(wav, engine.sr, text), target))
            print(f"  {tag}: sim {sims[-1]:.3f}  wer {wers[-1]:.2f}  rhythm {rhy[-1]:.2f}  heard: {heard}", flush=True)

    line = (f"{name} {label} {args.style}: similarity {np.mean(sims):.3f} (real clips {np.mean([e @ centroid for e in real]):.3f}), "
            f"wer {np.mean(wers):.2f}, rhythm {np.mean(rhy):.2f}, {len(sims)} samples, settings {settings}")
    print(line)
    print(f"RESULT sim={np.mean(sims):.4f} wer={np.mean(wers):.4f} rhythm={np.mean(rhy):.4f}")
    if not args.no_files:
        with open(SAMPLES / name / "scores.txt", "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
