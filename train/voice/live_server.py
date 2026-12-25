"""Live voice server for a GPU machine: speech-to-text -> small LLM -> character text-to-speech.

Same HTTP API as archive/prototype/app.py, so the TV app works with either:
  POST /voice   body: 16 kHz mono 16-bit PCM (usually chunked). Reply: WAV, plus URL-encoded
                X-Transcript and X-Reply headers.
  GET  /health  returns "ok".

Per request: Whisper turns speech into text (English, Hindi or Hinglish). A persona name at the
start ("NAME, open netflix") picks the persona for this turn; with "default" it also becomes
the default. The LLM gets the persona, the TV state (installed apps, app on screen, volume) and
the last few turns, and returns JSON: an action plus a short in-character reply. The action runs
on the TV over adb while the reply is spoken with the persona's fine-tuned voice.

Personas: data/personas.toml. Voices: data/teacher-runs/<character>/best.json (adapter per style)
and data/teacher-samples/<character>/reference-<style>.wav.
LLM: any OpenAI-compatible server with JSON-schema output, for example llama.cpp:
  llama-server -hf unsloth/Qwen3.5-0.8B-GGUF:Q8_0 --alias brain --port 8800 -ngl 99 -c 8192 \
      --reasoning off --no-mmproj

Hands-free: the TV app also streams its built-in mic to POST /listen. Every spoken sentence is
transcribed; one that starts with a persona name ("NAME, open netflix") runs as a command; the reply goes to the TV through GET /events (long poll) and GET /audio/<id>.

Run: uv run live_server.py [--port 8765] [--llm http://127.0.0.1:8800/v1]
"""

import argparse
import io
import json
import logging
import os
import random
import re
import sys
import threading
import time
import tomllib
import urllib.parse
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from common import REPO, RUNS, SAMPLES, STYLES, Transcriber
from evaluate import load_engine

sys.path.insert(0, str(REPO / "server"))
import tv  # noqa: E402  (adb helpers shared with the Pi server)
from brain import *  # noqa: E402,F401,F403  (tools, prompt, Brain, checks, actions)

SDK_ADB = Path.home() / "Android" / "Sdk" / "platform-tools"
if SDK_ADB.is_dir():
    os.environ["PATH"] = f"{SDK_ADB}{os.pathsep}{os.environ['PATH']}"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("live")

CLIPS = REPO / "data" / "clips"  # recorded commands + transcripts, for fine-tuning speech-to-text
class Voices:
    """One Chatterbox engine per adapter, with cached voice conditionals per persona.

    A persona's `voice` table picks the adapter ("base" = no fine-tune, "main" = the main run,
    otherwise the sweep's best adapter for its style) and the pace settings."""

    def __init__(self, personas: dict):
        self.personas = personas
        self.engines, self.conds, self.locks = {}, {}, {}
        for pid in personas:
            self._prepare(pid)

    def _adapter(self, p: dict) -> str | None:
        choice = p.get("voice", {}).get("adapter", "best")
        if choice == "base":
            return None
        if choice == "main":
            return str(RUNS / p["character"] / "output" / "new_lang_adapter")
        best = json.loads((RUNS / p["character"] / "best.json").read_text())
        return best.get(p["style"]) or best["calm"]

    def settings(self, pid: str) -> dict:
        p = self.personas[pid]
        out = dict(STYLES[p["style"]]["settings"])
        out.update({k: v for k, v in p.get("voice", {}).items() if k in ("exaggeration", "cfg_weight")})
        return out

    def _prepare(self, pid: str):
        if pid in self.conds:
            return
        p = self.personas[pid]
        adapter = self._adapter(p)
        key = adapter or f"base:{p['character']}"
        if key not in self.engines:
            log.info("loading voice for %s from %s", pid, adapter or "base model")
            self.engines[key] = load_engine(p["character"], adapter)
            self.locks[key] = threading.Lock()
        engine = self.engines[key]
        ref = SAMPLES / p["character"] / f"reference-{p['style']}.wav"
        engine.prepare_conditionals(str(ref), exaggeration=self.settings(pid)["exaggeration"])
        self.conds[pid] = (key, engine.conds)

    def speak(self, pid: str, text: str) -> bytes:
        key, conds = self.conds[pid]
        engine = self.engines[key]
        with self.locks[key]:
            engine.conds = conds
            wav = engine.generate(text=text, **self.settings(pid)).squeeze().cpu().numpy()
        return to_wav(wav, engine.sr)


def to_wav(x: np.ndarray, sr: int) -> bytes:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def chunks(handler):
    """Yields the request body piece by piece: chunked transfer (a live stream) or Content-Length."""
    if "chunked" not in handler.headers.get("Transfer-Encoding", ""):
        yield handler.rfile.read(int(handler.headers.get("Content-Length", 0)))
        return
    while True:
        line = handler.rfile.readline()
        if not line:  # client hung up mid-stream
            return
        size = int(line.split(b";")[0].strip(), 16)
        if size == 0:
            handler.rfile.readline()
            return
        data = handler.rfile.read(size)
        handler.rfile.readline()
        yield data


class Wake:
    """Keyword spotter for wake phrases ("hey NAME"), built from the persona names."""

    PREFIXES = ["hey", "yo", "ok", "okay"]

    def __init__(self, personas: dict, threshold: float = 0.25):
        import sherpa_onnx
        self.so = sherpa_onnx
        phrases = {}
        for pid, p in personas.items():
            for n in p["names"]:
                for pre in self.PREFIXES:
                    phrases[f"{pre} {n}".upper()] = pid
            for extra in p.get("wake", []):
                phrases[extra.upper()] = pid
        tokens = sherpa_onnx.text2token(list(phrases), tokens=str(KWS / "tokens.txt"), tokens_type="bpe",
                                        bpe_model=str(KWS / "bpe.model"))
        kw_file = REPO / "data" / ".wake-keywords.txt"
        kw_file.write_text("".join(f"{' '.join(t)} @{pid}\n" for t, pid in zip(tokens, phrases.values())))
        self.kws = sherpa_onnx.KeywordSpotter(
            tokens=str(KWS / "tokens.txt"), encoder=str(KWS / "encoder.onnx"), decoder=str(KWS / "decoder.onnx"),
            joiner=str(KWS / "joiner.onnx"), keywords_file=str(kw_file), num_threads=2,
            keywords_score=1.5, keywords_threshold=threshold)
        log.info("wake phrases: %d", len(phrases))

    def stream(self):
        return self.kws.create_stream()

    def feed(self, stream, audio: np.ndarray):
        """Returns the persona id of a wake phrase heard in this audio, or None."""
        stream.accept_waveform(16000, audio)
        while self.kws.is_ready(stream):
            self.kws.decode_stream(stream)
            r = self.kws.get_result(stream)
            if r:
                self.kws.reset_stream(stream)
                return r
        return None


KWS = REPO / "android" / "assistant" / "assets" / "kws"
MIC_GAIN = 30.0         # the TV's built-in mic is about 30-40 dB quieter than a normal mic
FRAME = 320             # 20 ms
END_SILENCE_S = 0.8     # silence that ends a command
NO_SPEECH_S = 4.0       # give up if no command follows the wake phrase
MAX_COMMAND_S = 8.0
FOLLOWUP_S = 8.0        # after a reply, the next sentence needs no wake word
class Events:
    """Per-TV queue of events the TV app polls: wake (show "Listening"), reply (text + audio id)."""

    def __init__(self):
        self.queues: dict[str, "queue.Queue"] = {}
        self.audio: dict[str, bytes] = {}
        self.mute_until: dict[str, float] = {}  # ignore the mic while the TV plays our reply
        self.followup: dict[str, tuple] = {}     # (until, persona): after a reply, no wake word needed

    def q(self, host):
        import queue
        return self.queues.setdefault(host, queue.Queue())

    def push(self, host, event: dict):
        self.q(host).put(event)

    def add_audio(self, wav: bytes) -> str:
        aid = f"{time.time_ns():x}"
        self.audio[aid] = wav
        for old in list(self.audio)[:-20]:
            del self.audio[old]
        return aid


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--llm", default="http://127.0.0.1:8800/v1")
    ap.add_argument("--search", default=os.environ.get("TV_SEARCH_URL", ""),
                    help="SearXNG base URL for web_search, for example http://PI_IP:8888")
    ap.add_argument("--wake-threshold", type=float, default=0.25, help="lower = more sensitive")
    args = ap.parse_args()

    cfg = load_personas()
    args.search = args.search or cfg.get("search_url", "")
    brain = Brain(cfg, args.llm)
    whisper = Transcriber()
    # Vocabulary hint: Whisper keeps romanized Hindi words and names it has just "seen" instead of
    # mapping them to English sound-alikes ("kam kar" -> "come career").
    names = sorted({n for p in cfg["persona"].values() for n in p["names"][:2]})
    hint = (", ".join(names) + ". " + ", ".join(APP_NAMES.values()) + ". "
            "volume kam kar, awaaz badhao, khol, kholo, laga, chala, click kar, neeche, upar, "
            "aage, peeche, ruko, band kar, dhundo, search kar, bhai, yaar.")
    prompt_ids = whisper.asr.tokenizer.get_prompt_ids(hint, return_tensors="pt").to("cuda")
    stt_lock = threading.Lock()
    CLIPS.mkdir(parents=True, exist_ok=True)

    def stt(audio, sr):  # the speech pipeline is shared by the mic stream and turns: one call at a time
        with stt_lock:
            text = whisper.asr({"raw": audio.astype(np.float32), "sampling_rate": sr},
                               generate_kwargs={"language": "en", "prompt_ids": prompt_ids})["text"].strip()
            return text[len(hint):].strip() if text.startswith(hint) else text

    def save_clip(audio: np.ndarray, heard: str, extra: dict) -> None:
        """Every spoken command, kept for fine-tuning Whisper on this user's voice (data/ is untracked)."""
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}.wav"
        (CLIPS / name).write_bytes(to_wav(audio, 16000))
        with open(CLIPS / "clips.jsonl", "a") as f:
            f.write(json.dumps({"file": name, "heard": heard, "text": "", **extra}, ensure_ascii=False) + "\n")
    voices = Voices(cfg["persona"])
    events = Events()
    tvstate = TvState()
    pool = ThreadPoolExecutor(4)
    turn_lock = threading.Lock()  # one turn at a time keeps history and persona state simple

    def run_turn(host: str, audio: np.ndarray, forced: str | None = None, t0: float | None = None,
                 heard: str | None = None):
        """Speech -> text -> LLM decision -> action on the TV + spoken reply. Returns (heard, say, wav)."""
        with turn_lock:
            t1 = time.time()
            state_f = pool.submit(TvState.now, host)
            apps_f = pool.submit(tvstate.installed, host)
            if heard is None:
                heard = stt(audio, 16000)
            if audio is not None and len(audio):
                pool.submit(save_clip, audio, heard, {"host": host})
            t2 = time.time()
            state, apps = state_f.result(), apps_f.result()
            pid, text = brain.pick_persona(heard)
            if forced and pid == brain.default and forced != pid:
                pid = forced  # the wake phrase named the persona
            persona = brain.personas[pid]
            if is_noise(heard):  # silence: never let a made-up "Thank you." drive the TV
                decision = {"action": "chat", "app": "", "level": 0, "query": "",
                            "say": random.choice(persona["lines"]["none"])}
            elif not text.strip():
                decision = {"action": "chat", "app": "", "level": 0, "say": persona["lines"]["hello"][0]}
            else:
                try:
                    decision = brain.decide(pid, text, list(apps), state)
                except Exception:
                    log.exception("llm failed")
                    decision = {"action": "chat", "app": "", "level": 0, "say": persona["lines"]["unknown"][0]}
            t3 = time.time()
            if decision["action"] == "web_search":
                try:
                    if not args.search:
                        raise RuntimeError("no --search URL")
                    results = web_search(args.search, decision.get("query") or text)
                    decision["say"] = brain.answer(pid, text, results) or decision["say"]
                    decision["sources"] = [r.get("url", "") for r in results[:3]]
                except Exception:
                    log.exception("web search failed")
                    decision["say"] = random.choice(persona["lines"]["unknown"])
            pool.submit(act, host, decision, apps, state)
            wav = voices.speak(pid, decision["say"])
            t4 = time.time()
        log.info(json.dumps({"upload_s": round(t1 - (t0 or t1), 2), "stt_s": round(t2 - t1, 2),
                             "llm_s": round(t3 - t2, 2), "tts_s": round(t4 - t3, 2), "heard": heard, "persona": pid,
                             **decision, "screen": state["screen"], "tv": host}, ensure_ascii=False))
        return heard, decision["say"], wav

    generic_wake = set(cfg.get("wake_words", []))

    def addressed(text: str) -> str | None:
        """The persona a heard sentence is addressed to: a persona name within its first few words."""
        words = re.sub(r"[^a-z ]", " ", text.lower()).split()
        head = " ".join(words[:4])
        for name, pid in brain.names:
            if re.search(rf"\b{re.escape(name)}\b", head):
                return pid
        if set(words[:2]) & generic_wake:
            return brain.default
        return None

    def wake_turn(host: str, pid: str, audio: np.ndarray, heard: str):
        try:
            events.push(host, {"type": "wake", "persona": pid})
            _, say, wav = run_turn(host, audio, forced=pid, heard=heard)
            seconds = (len(wav) - 44) / (2 * 24000)
            events.mute_until[host] = time.time() + seconds + 1.5
            events.followup[host] = (events.mute_until[host] + FOLLOWUP_S, pid)
            events.push(host, {"type": "reply", "heard": heard, "say": say, "audio": events.add_audio(wav)})
        except Exception:
            log.exception("wake turn failed")
            events.mute_until[host] = 0
            events.push(host, {"type": "done"})

    def listen(handler, host: str):
        """Reads the TV's always-on mic stream. Each spoken sentence is transcribed; one that starts
        with a persona name ("NAME, open netflix") is run as a command."""
        pending = b""
        floor = 0.01             # running noise level (after gain)
        speech, spoke_t, silent = [], 0.0, 0.0
        debug = []
        log.info("mic stream from %s", host)
        for data in chunks(handler):
            pending += data
            n = len(pending) // (FRAME * 2) * FRAME * 2
            if not n:
                continue
            frames = np.frombuffer(pending[:n], np.int16).astype(np.float32) / 32768
            pending = pending[n:]
            debug.append(frames)
            if sum(len(d) for d in debug) >= 16000 * 10:  # every 10 s: log the level, keep the clip
                clip = np.concatenate(debug)
                debug.clear()
                log.info("mic %s: peak %.4f rms %.5f noise(after gain) %.4f", host, float(abs(clip).max()),
                         float(np.sqrt((clip ** 2).mean())), floor)
                import soundfile as sf
                sf.write(REPO / "data" / ".mic-last10s.wav", clip, 16000)
            if time.time() < events.mute_until.get(host, 0):
                speech, silent = [], 0.0
                continue
            audio = np.clip(frames * MIC_GAIN, -1, 1)
            for f in audio.reshape(-1, FRAME):
                rms = float(np.sqrt((f ** 2).mean()))
                loud = rms > max(3 * floor, 0.01)
                if not speech:
                    floor = 0.98 * floor + 0.02 * rms if rms < 2 * floor else 0.999 * floor + 0.001 * rms
                if loud or speech:
                    speech.append(f)
                    silent = 0.0 if loud else silent + FRAME / 16000
                seconds = len(speech) * FRAME / 16000
                if speech and (silent >= END_SILENCE_S or seconds >= MAX_COMMAND_S):
                    clip = np.concatenate(speech)
                    speech, silent = [], 0.0
                    if seconds - END_SILENCE_S < 0.3:
                        continue
                    clip = clip / max(float(abs(clip).max()), 1e-4) * 0.5  # the TV mic is quiet: normalize
                    heard = stt(clip, 16000)
                    pid = addressed(heard)
                    until, last = events.followup.get(host, (0, None))
                    if not pid and time.time() < until and not is_noise(heard):
                        pid = last
                    log.info("heard (%s, %.1fs): %s", pid or "not for us", seconds, heard)
                    if pid:
                        events.mute_until[host] = time.time() + 30  # until the reply is ready
                        pool.submit(wake_turn, host, pid, clip, heard)
        log.info("mic stream from %s ended", host)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            host = self.client_address[0]
            if self.path == "/health":
                self._send(200, b"ok", "text/plain")
            elif self.path == "/events":
                import queue
                try:
                    ev = events.q(host).get(timeout=25)
                    self._send(200, json.dumps(ev).encode(), "application/json")
                except queue.Empty:
                    self._send(204, b"", "text/plain")
            elif self.path.startswith("/audio/"):
                wav = events.audio.get(self.path.split("/")[-1].removesuffix(".wav"))
                if wav is None:
                    self.send_error(404)
                else:
                    self._send(200, wav, "audio/wav")
            else:
                self.send_error(404)

        def do_POST(self):
            host = self.client_address[0]
            if self.path == "/listen":
                listen(self, host)
                self._send(200, b"bye", "text/plain")
                return
            if self.path != "/voice":
                self.send_error(404)
                return
            t0 = time.time()
            pcm = b"".join(chunks(self))
            if not pcm:
                return
            heard, say, wav = run_turn(host, np.frombuffer(pcm, np.int16).astype(np.float32) / 32768, t0=t0)
            self._send(200, wav, "audio/wav", {"X-Transcript": urllib.parse.quote(heard),
                                               "X-Reply": urllib.parse.quote(say)})

        def _send(self, code, body, ctype, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *a):
            pass

    log.info("listening on :%d", args.port)
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
