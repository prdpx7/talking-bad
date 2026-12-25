#!/usr/bin/env python3
"""Write made-up turns for the telemetry screenshots in docs/images.

    python3 tools/demo_turns.py /tmp/demo-turns
    TURN_LOG=/tmp/demo-turns python3 server/telemetry.py

The turns use the example characters (Max and Ada) and Big Buck Bunny, so the page shows no real
evening. They are dated today, ending at the current time, so the page shows them as the last session.
"""
import datetime as dt
import json
import pathlib
import sys

# heard, persona, path, action, say, stt_s, brain_s, tts_s, cached voice, extra decision fields
TURNS = [
    ("Max, open YouTube", "max", "parser", "open_app", "YouTube, coming up.", 0.24, 0.01, 0.0, True, {"app": "YouTube"}),
    ("volume kam karo", "max", "parser", "volume_down", "Turning it down.", 0.27, 0.01, 0.0, True, {}),
    ("Max, recommend something", "max", "brain", "none_chat", "What are you in the mood for? Action, comedy, something scary?", 0.21, 1.62, 0.18, False, {}),
    ("comedy", "max", "brain", "recommend", "Try Big Buck Bunny. Short, silly, perfect for tonight.", 0.33, 1.41, 0.17, False, {"query": "Big Buck Bunny"}),
    ("play it", "max", "brain", "find_title", "Opening Big Buck Bunny.", 0.22, 1.21, 0.0, True, {"query": "Big Buck Bunny"}),
    ("Ada, what's the weather like on Mars?", "ada", "web", "web_search", "Cold. About minus sixty degrees on average.", 0.36, 2.06, 0.21, False, {"query": "weather on Mars"}),
    ("Ada, how was your day?", "ada", "chat", "chat", "Quiet. I watched the same bunny cartoon four times. You?", 0.25, 1.38, 0.2, False, {}),
    ("pause", "ada", "parser", "pause", "Paused.", 0.23, 0.01, 0.0, True, {}),
    ("Ada, tell me a joke", "ada", "chat", "chat", "Why did the remote go to therapy? Too many buttons pushed.", 0.3, 1.52, 0.19, False, {}),
]


def row(t: dt.datetime, turn: tuple) -> dict:
    heard, persona, path, action, say, stt, brain, tts, cached, extra = turn
    decision = {"action": "chat" if action == "none_chat" else action, "app": "", "level": 0, "query": "", "say": say}
    decision.update(extra)
    if path == "parser":
        decision["parsed"] = True
    if path == "chat":
        decision["chat_model"] = True
    first = round(stt + brain + tts + 0.04, 2)
    return {
        "time": t.strftime("%Y-%m-%d %H:%M:%S"),
        "audio_s": 1.6, "upload_s": 0.02, "stt_s": stt, "brain_s": brain, "tts_s": tts,
        "heard": heard, "persona": persona, "decision": decision, "actions": [],
        "screen": "Home", "cached_voice": cached,
        "models": {"stt": "moon-live", "brain": "parser" if path == "parser" else "talking-bad-brain-1.2b-q4_0.gguf",
                   "tts": "cached-line" if cached else "piper"},
        "first_audio_s": first, "total_s": round(first + 0.9, 2),
    }


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: demo_turns.py OUT_DIR")
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now().replace(microsecond=0)
    start = now - dt.timedelta(minutes=3 * (len(TURNS) - 1))
    lines = [json.dumps(row(start + dt.timedelta(minutes=3 * i), t)) for i, t in enumerate(TURNS)]
    (out / "turns.jsonl").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} turns to {out / 'turns.jsonl'}")


if __name__ == "__main__":
    main()
