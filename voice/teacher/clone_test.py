"""Zero-shot cloning test with the multilingual Chatterbox model, at two emotion settings.

Usage: uv run clone_test.py [CHARACTER ...]   (default: every dataset with a style.csv)

For each character: build a ~10 s reference from its most energetic clips, speak the test
sentences at each setting, and print ECAPA similarity to held-out real clips. For scale it
also prints the similarity of the real clips themselves and of the other characters' clips.
Writes data/teacher-samples/<character>/<setting>_<n>.wav and report.txt.

For the English model and fine-tuned adapters, use evaluate.py.
"""

import sys

import numpy as np
import soundfile as sf
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

from common import DATASETS, SAMPLES, SENTENCES, Embedder, build_reference, held_out

SETTINGS = {"calm": {"exaggeration": 0.5, "cfg_weight": 0.5}, "lively": {"exaggeration": 0.8, "cfg_weight": 0.3}}


def main(names: list[str]) -> None:
    names = names or sorted(p.name for p in DATASETS.iterdir() if (p / "style.csv").exists())
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    embed = Embedder()
    refs = {name: build_reference(name, "excited", embed) for name in names}
    cents = {name: held_out(embed, name, refs[name][1]) for name in names}

    for name in names:
        c, real = cents[name]
        lines = [f"{name}: held-out real clips vs centroid = {np.mean([e @ c for e in real]):.3f}"]
        for other in names:
            if other != name:
                lines.append(f"{name}: {other}'s real clips vs {name} centroid = "
                             f"{np.mean([e @ c for e in cents[other][1]]):.3f}")
        for setting, params in SETTINGS.items():
            sims = []
            for k, text in enumerate(SENTENCES, 1):
                wav = tts.generate(text, language_id="en", audio_prompt_path=str(refs[name][0]), **params)
                wav = wav.squeeze().cpu().numpy()
                sf.write(SAMPLES / name / f"{setting}_{k}.wav", wav, tts.sr)
                sims.append(float(embed(wav, tts.sr) @ c))
            lines.append(f"{name}: clone '{setting}' {params} vs centroid = {np.mean(sims):.3f} "
                         f"(min {min(sims):.3f}, max {max(sims):.3f})")
        (SAMPLES / name / "report.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
