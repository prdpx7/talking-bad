"""Fine-tune Chatterbox (standard English model) on one character with LoRA.

Usage:
  uv run finetune.py setup                  clone the training toolkit, download the base model
  uv run finetune.py train CHARACTER [--epochs N] [--variant NAME] [--lr X] [--rank R] [--boost N]

Uses gokhaneraslan/chatterbox-finetuning (Apache-2.0) at a pinned commit, unmodified. It
trains LoRA adapters on T3, the model part that turns text into speech tokens (rhythm,
pacing, pronunciation). The S3Gen decoder stays frozen; the voice timbre comes from the
reference clip given at inference.

Input:  data/datasets/<character>/ (wavs + metadata.csv + style.csv from the pipeline)
Output: data/teacher-runs/<character>/ (preprocessed features, checkpoints, test audio)
"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

from common import build_reference

REPO = Path(__file__).resolve().parents[2]
TOOLKIT = Path(__file__).resolve().parent / "third_party" / "chatterbox-finetuning"
TOOLKIT_URL = "https://github.com/gokhaneraslan/chatterbox-finetuning"
TOOLKIT_COMMIT = "2a6aba38365782fce8258a6f51708ac19c8093ce"
BASE_MODEL = REPO / "models" / "chatterbox-base"
DATASETS = REPO / "data" / "datasets"
RUNS = REPO / "data" / "teacher-runs"

TEST_TEXT = "Okay, okay, it's queued up. Let's go!"


def use_toolkit() -> None:
    if not TOOLKIT.exists():
        raise SystemExit("toolkit missing: run `uv run finetune.py setup` first")
    sys.path.insert(0, str(TOOLKIT))
    os.chdir(TOOLKIT)  # the toolkit imports its own `src` package by relative path


def setup() -> None:
    if not TOOLKIT.exists():
        TOOLKIT.parent.mkdir(exist_ok=True)
        subprocess.run(["git", "clone", "-q", TOOLKIT_URL, str(TOOLKIT)], check=True)
    subprocess.run(["git", "-C", str(TOOLKIT), "checkout", "-q", TOOLKIT_COMMIT], check=True)
    use_toolkit()
    import setup as toolkit_setup  # noqa: E402  (the toolkit's setup.py)

    BASE_MODEL.mkdir(parents=True, exist_ok=True)
    for name, url in toolkit_setup.CHATTERBOX_FILES.items():
        toolkit_setup.download_file(url, str(BASE_MODEL / name))
    print(f"toolkit at {TOOLKIT_COMMIT[:7]}, base model in {BASE_MODEL}")


def write_metadata(name: str, run: Path, boost: int) -> list[str]:
    """Toolkit format: id|raw text|normalized text. Phone and dull clips are left out.

    boost > 1 repeats energetic clips (energy > 0.5) that many times, so the model hears the
    character's livelier delivery more often. Returns the clip ids, repeats included.
    """
    style = {r["id"]: r for r in csv.DictReader(open(DATASETS / name / "style.csv"))}
    rows = [line.rstrip("\n").split("|", 1) for line in open(DATASETS / name / "metadata.csv")]
    rows = [(uid, text) for uid, text in rows if uid in style and style[uid]["phone"] != "1"]
    with open(run / "metadata.csv", "w") as f:
        for uid, text in rows:
            f.write(f"{uid}|{text}|{text}\n")
    ids = []
    for uid, _ in rows:
        ids += [uid] * (boost if float(style[uid]["energy"]) > 0.5 else 1)
    return ids


def link_selected(cache: Path, selected: Path, ids: list[str]) -> None:
    """The toolkit trains on every .pt in its folder, so give it a folder with only these clips."""
    if selected.exists():
        for f in selected.iterdir():
            f.unlink()
    selected.mkdir(parents=True, exist_ok=True)
    seen: dict[str, int] = {}
    for uid in ids:
        if not (cache / f"{uid}.pt").exists():
            continue  # the toolkit skipped it (too long, unreadable)
        seen[uid] = seen.get(uid, 0) + 1
        suffix = "" if seen[uid] == 1 else f"__{seen[uid]}"
        (selected / f"{uid}{suffix}.pt").symlink_to(cache / f"{uid}.pt")


def train(name: str, epochs: int, variant: str = "main", lr: float = 1e-4, rank: int = 32, boost: int = 1) -> Path:
    """Train one LoRA adapter. Returns its directory.

    Features are extracted once per clip into data/teacher-runs/<name>/preprocess/ and reused.
    variant "main" writes to output/ (what evaluate.py --tuned uses); others to output-<variant>/.
    """
    run = RUNS / name
    run.mkdir(parents=True, exist_ok=True)
    ids = write_metadata(name, run, boost)
    cache, selected = run / "preprocess", run / f"selected-{variant}"
    cache.mkdir(exist_ok=True)
    missing = sorted({u for u in ids if not (cache / f"{u}.pt").exists()})
    if missing:
        lines = {line.split("|", 1)[0]: line for line in open(run / "metadata.csv")}
        (run / "metadata-missing.csv").write_text("".join(lines[u] for u in missing))
    reference, _ = build_reference(name, "excited")  # only used for the toolkit's progress samples
    output = run / ("output" if variant == "main" else f"output-{variant}")
    print(f"{name} [{variant}]: {len(set(ids))} clips, {len(ids)} with repeats, {len(missing)} to preprocess, "
          f"lr {lr}, rank {rank}, {epochs} epochs")

    use_toolkit()
    import train as toolkit_train  # noqa: E402
    from src.config import TrainConfig  # noqa: E402

    def make_config():
        c = TrainConfig(is_turbo=False, is_nano=False, extend_vocab=False, is_lora=True,
                        model_dir=str(BASE_MODEL), wav_dir=str(DATASETS / name / "wavs"),
                        output_dir=str(output), inference_prompt_path=str(reference),
                        inference_test_text=TEST_TEXT, num_epochs=epochs, save_steps=100000, logging_steps=20,
                        new_vocab_size=2454, learning_rate=lr, lora_r=rank, lora_alpha=2 * rank)
        # Plain class attributes in the toolkit's config, not dataclass fields.
        c.ljspeech, c.json_format = True, False
        c.csv_path = str(run / "metadata-missing.csv")
        c.preprocessed_dir = str(cache)
        c.preprocess = True          # always call the step below; it decides what to do
        return c

    original = toolkit_train.preprocess_dataset_ljspeech

    def preprocess_then_select(cfg, engine):
        if missing:
            original(cfg, engine)    # extract features for new clips into the cache
        link_selected(cache, selected, ids)
        cfg.preprocessed_dir = str(selected)

    toolkit_train.TrainConfig = make_config
    toolkit_train.preprocess_dataset_ljspeech = preprocess_then_select
    toolkit_train.main()
    return output / "new_lang_adapter"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup")
    t = sub.add_parser("train")
    t.add_argument("character")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--variant", default="main", help="name for this setup; main writes output/")
    t.add_argument("--lr", type=float, default=1e-4, help="learning rate (default 1e-4)")
    t.add_argument("--rank", type=int, default=32, help="LoRA rank; alpha is 2x rank (default 32)")
    t.add_argument("--boost", type=int, default=1, help="repeat energetic clips this many times (default 1)")
    args = ap.parse_args()
    if args.cmd == "setup":
        setup()
    else:
        train(args.character, args.epochs, args.variant, args.lr, args.rank, args.boost)


if __name__ == "__main__":
    main()
