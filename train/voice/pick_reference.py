"""Choose the reference clips for a character and style by listening tests, not by rules.

Usage:
  uv run pick_reference.py CHARACTER [--style excited|calm] [--candidates 10] [--adapter DIR]

Builds several candidate references from reference_pool() (different groups of good clips),
speaks a few test sentences with each, and scores the output:
  score = similarity to held-out real clips - 0.5 * word error rate - 0.05 * rhythm distance
The best candidate is saved as data/teacher-samples/<character>/reference-<style>.txt (the
clip list) and .wav; build_reference() uses it from then on. Clips a human marks "ref" on the
review page still take priority.
"""

import argparse

import numpy as np
import torch

from common import (REPO, STYLES, Embedder, Transcriber, character_sentences, chosen_file, held_out, reference_pool,
                    rhythm, rhythm_distance, rhythm_target, wer, write_reference)
from evaluate import load_engine

TEST_SENTENCES = 3


def candidates(pool, count: int, size: int = 4) -> list[list]:
    """Groups of clips: a sliding window over the ranked pool, then seeded random draws."""
    groups = [pool[i:i + size] for i in range(0, max(1, len(pool) - size + 1), 2)][: count // 2]
    rng = np.random.default_rng(0)
    while len(groups) < count and len(pool) > size:
        groups.append([pool[i] for i in sorted(rng.choice(len(pool), size, replace=False))])
    return groups


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("character")
    ap.add_argument("--style", choices=sorted(STYLES), default="excited")
    ap.add_argument("--candidates", type=int, default=10)
    ap.add_argument("--adapter", help="score with this LoRA adapter instead of the base model")
    args = ap.parse_args()
    name, style = args.character, STYLES[args.style]
    sentences = (character_sentences(name, args.style) or style["sentences"])[:TEST_SENTENCES]

    embed = Embedder()
    pool = reference_pool(name, args.style, embed, limit=30)
    if len(pool) < 2:
        raise SystemExit(f"{name}: only {len(pool)} usable clips for {args.style}")
    groups = candidates(pool, args.candidates)
    in_any = {f.stem for g in groups for f in g}
    centroid, _ = held_out(embed, name, in_any, n=80)  # judge against clips no candidate uses
    engine = load_engine(name, args.adapter)
    transcribe = Transcriber()

    target = rhythm_target(name, args.style)
    results = []
    for k, group in enumerate(groups, 1):
        path, used = write_reference(name, f"{args.style}-try", group)
        sims, errs, rhy = [], [], []
        for j, text in enumerate(sentences):
            torch.manual_seed(j)  # same seed per sentence for every candidate
            wav = engine.generate(text=text, audio_prompt_path=str(path), **style["settings"]).squeeze().cpu().numpy()
            sims.append(float(embed(wav, engine.sr) @ centroid))
            errs.append(wer(text, transcribe(wav, engine.sr)))
            rhy.append(rhythm_distance(*rhythm(wav, engine.sr, text), target))
        score = float(np.mean(sims) - 0.5 * np.mean(errs) - 0.05 * np.mean(rhy))
        results.append((score, group))
        print(f"  candidate {k}: score {score:.3f} sim {np.mean(sims):.3f} wer {np.mean(errs):.2f} rhythm {np.mean(rhy):.2f} "
              f"clips {[f.stem for f in group if f.stem in used]}", flush=True)
    path.unlink(missing_ok=True)

    score, best = max(results, key=lambda r: r[0])
    _, used = write_reference(name, args.style, best)
    chosen_file(name, args.style).write_text("\n".join(str(f.relative_to(REPO)) for f in best if f.stem in used) + "\n")
    print(f"{name} {args.style}: best score {score:.3f}, clips {sorted(used)}")


if __name__ == "__main__":
    main()
