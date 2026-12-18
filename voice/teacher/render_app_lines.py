"""Renders the TV app's own messages in each persona's cloned voice, into the app's resources.

The app speaks these itself when the server is unreachable, it heard nothing, or a step fails, in the voice of
the persona that answered last (personas are sticky), so even errors sound like the character. Run on the GPU,
then rebuild the app.

Run: cd voice/teacher && uv run render_app_lines.py [--persona NAME]   (default: every persona)
Output: android/assistant/res/raw/<name>.wav for the default persona, <name>_<persona>.wav for the others
(16 kHz mono)
"""

import argparse
import io
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import live_server as ls  # noqa: E402
from brain import load_personas  # noqa: E402

LINES = {  # resource name -> what the default persona says (the app shows its own text on screen). Other personas
    # take theirs from [persona.<id>.app_lines] in data/personas.toml; a persona without them is not rendered.
    "offline": "Yo, the voice server is down, man. Check the Pi.",
    "slow": "Man, the server is too slow right now. Try again.",
    "unreachable": "I can't reach the server, yo. Try again.",
    "mic": "The mic isn't ready. Press it again, man.",
    "no_speech": "I didn't hear anything, man.",
    "cant_here": "Yo, I couldn't do that on this screen.",
    "not_set": "Yo, nobody set up my server yet.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", default="")
    ap.add_argument("--only", default="", help="comma-separated resource names to render again")
    args = ap.parse_args()
    cfg = load_personas()
    default = cfg.get("default", next(iter(cfg["persona"])))
    out = ls.REPO / "android" / "assistant" / "res" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    import librosa
    texts = {pid: LINES if pid == default else p.get("app_lines", {}) for pid, p in cfg["persona"].items()}
    for pid in [args.persona] if args.persona else [p for p in texts if texts[p]]:
        voices = ls.Voices({pid: cfg["persona"][pid]})
        for name, text in texts[pid].items():
            if args.only and name not in args.only.split(","):
                continue
            key, conds = voices.conds[pid]
            engine = voices.engines[key]
            engine.conds = conds
            x = engine.generate(text=text, **voices.settings(pid)).squeeze().cpu().numpy()
            x = librosa.resample(x, orig_sr=engine.sr, target_sr=16000)
            pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm.tobytes())
            file = f"{name}.wav" if pid == default else f"{name}_{pid}.wav"
            (out / file).write_bytes(buf.getvalue())
            print(file, f"{len(pcm) / 16000:.1f}s", text)

if __name__ == "__main__":
    main()
