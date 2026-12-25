"""Build a listen set for a trained Piper voice: the teacher (Chatterbox) clip next to the Piper voice on the
same training line, plus Piper on new in-character lines it never trained on.

Run: python3 train/voice/make_listen_set.py PERSONA [--n 4] [--new 4]
Writes data/listen/<persona>-piper/ (MP3 + manifest.json) for tools/listen_server.py.
Needs ffmpeg and the piper CLI in PIPER_DIR/.venv (default ../piper1-gpl).
"""

import argparse
import json
import os
import random
import subprocess
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
PIPER = Path(os.environ.get("PIPER_DIR", REPO.parent / "piper1-gpl")) / ".venv" / "bin" / "piper"


def mp3(src: Path, dst: Path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-b:a", "64k", str(dst)],
                   check=True)


def speak(model: Path, text: str, wav: Path):
    # Same synthesis as the Pi (server/piper_speak.py: whole line, low noise).
    subprocess.run([str(PIPER.parent / "python"), str(REPO / "server" / "piper_speak.py"), str(model), str(wav)],
                   input=text.encode(), check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("persona")
    ap.add_argument("--n", type=int, default=4, help="training lines, teacher next to Piper")
    ap.add_argument("--new", type=int, default=4, help="new lines, Piper only")
    args = ap.parse_args()
    p = args.persona
    src = DATA / "piper" / p
    model = src / f"{p}.onnx"
    out = DATA / "listen" / f"{p}-piper"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1)

    rows = [line.rstrip("\n").split("|", 1) for line in open(src / "metadata.csv")]
    seen = {t for _, t in rows}
    items = []
    for i, (cid, text) in enumerate(rng.sample([r for r in rows if len(r[1]) > 35], args.n), 1):
        mp3(src / "wavs" / f"{cid}.wav", out / f"{i}-teacher.mp3")
        speak(model, text, out / "tmp.wav")
        mp3(out / "tmp.wav", out / f"{i}-piper.mp3")
        items.append({"text": text, "clips": [{"label": "Original", "file": f"{i}-teacher.mp3"},
                                              {"label": "Trained", "file": f"{i}-piper.mp3"}]})
    lines = tomllib.load(open(DATA / "brain" / "handmade.toml", "rb")).get(p, {})
    fresh = [t for group in lines.values() for t in group if "{" not in t and t not in seen and len(t) > 20]
    for j, text in enumerate(rng.sample(fresh, min(args.new, len(fresh))), args.n + 1):
        speak(model, text, out / "tmp.wav")
        mp3(out / "tmp.wav", out / f"{j}-new.mp3")
        items.append({"text": text, "clips": [{"label": "Trained (new line)", "file": f"{j}-new.mp3"}]})
    (out / "tmp.wav").unlink(missing_ok=True)
    note = (f"Top {args.n}: original voice vs trained Pi voice, same line. "
            f"Rest: trained voice on lines it never heard. Approve to put it on the Pi.")
    (out / "manifest.json").write_text(json.dumps({"title": f"{p.capitalize()}: trained voice", "note": note,
                                                   "items": items}, indent=1, ensure_ascii=False))
    print("wrote", out, len(items), "items")


if __name__ == "__main__":
    main()
