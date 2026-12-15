"""Voice server for CPU devices (Pi 5, phone-class boards): the GPU server's behavior with small models.

  POST /v2/voice  body: 16 kHz mono 16-bit PCM; header X-TV-State: URL-encoded JSON from the TV app
                  (installed apps, foreground package, volume). reply: JSON {heard, persona, voice, actions};
                  the TV app executes the actions (docs/specs/app-actions.md). No adb from the server.
  POST /voice     old API: WAV reply with X-Transcript / X-Reply headers, actions run over adb.
  GET  /health
  GET  /collect   recording page for a labelled test set (tools/make_prompts.py): the page arms one prompt, the
                  next remote-mic turn is saved with that label to COLLECT_DIR and nothing runs on the TV.

Steps: whisper.cpp server (speech-to-text, with a vocabulary prompt) -> brain.py (clean-up, persona,
fine-tuned LLM on llama-server, slot checks) -> web search or an adb action on the TV -> Piper voice.
The TV's address is the address the request came from.

Environment:
  MOONSHINE    folder of a Moonshine ONNX export (voice/speech/export_moonshine.py): the speech-to-text,
               about 0.3 s per command on a Pi 5. Unset: use the whisper.cpp server below.
  WHISPER_URL  whisper.cpp server, default http://127.0.0.1:8181
  LLM_URL      llama-server with the fine-tuned brain, default http://127.0.0.1:8282/v1
  CHAT_URL     llama-server with the chat model (chat.py), one slot per persona. Unset: the brain's own lines.
               A request with header X-Stream: 1 gets NDJSON: the usual reply first, then {"voice": ...} lines,
               one per further sentence, each sent as soon as it is spoken.
  WHERE_CACHE  where.py title lookups (default where-cache.json)
  VOICE_CACHE  pre-rendered character lines (voice/teacher/render_lines.py); a persona sets `piper = "path.onnx"`
               for its own trained voice (voice/piper/train_voice.sh). There is no generic voice.
  TURN_LOG     folder that keeps every turn (audio + decision), default ./turns
  TV_CONFIG    personas.toml (personas, tools, search_url)
  COLLECT_DIR  prompts.jsonl in, collect.jsonl + clips/ out, default TURN_LOG/../collect
  PORT         default 8765
"""

import io
import json
import re
import logging
import os
import time
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import brain
import chat
import piper_speak
import where

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("edge")

WHISPER_URL = os.environ.get("WHISPER_URL", "http://127.0.0.1:8181")
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8282/v1")
CHAT_URL = os.environ.get("CHAT_URL", "")
QUOTED = re.compile(r"[\"“]([A-Z0-9][^\"”]{1,40})[\"”]")


# Actions the brain knows but no executor runs yet (picture needs Sony IP Control, power off has no app path,
# the computer and media tools need their server-side scripts).
NOT_READY = {"brightness_up", "brightness_down", "brightness_set", "picture_mode", "power_off", "request_movie",
             "pi_status", "herdr_open", "claude_start", "timer_set"}


PLAY_IT = re.compile(r"^(?:ok(?:ay)?|yes|yeah|haan|sure|chalo)?\W*(?:play|chalao|lagao|laga do|chala do|start)?\W*"
                     r"(?:it|that|this|that one|this one|wahi|woh|vo)?\W*(?:please|karo|kar do|do)?\W*$", re.I)
PICK_TTL_S = 180  # "play it" after a suggestion means the suggested title for this long


GREETING = re.compile(r"\b(hi|hello|hey|yo|what'?s up|whats up|sup|kya haal|kaise ho|kaisa hai|namaste|what'?s going on)\b", re.I)


def read_chunked(rfile) -> bytes:
    """Chunked request body (the TV streams while the user speaks); a hang-up returns what arrived."""
    body = bytearray()
    while True:
        line = rfile.readline()
        if not line:
            return bytes(body)
        size = int(line.split(b";")[0].strip(), 16)
        if size == 0:
            rfile.readline()
            return bytes(body)
        body += rfile.read(size)
        rfile.readline()


LOG_DIR = Path(os.environ.get("TURN_LOG", "turns"))
COLLECT_DIR = Path(os.environ.get("COLLECT_DIR") or LOG_DIR.parent / "collect")
COLLECT_ARM_S = 300  # an armed prompt waits this long for its recording, then normal use resumes
COLLECT_PAGE = (Path(__file__).parent / "collect.html")


def collect_prompts() -> list[dict]:
    f = COLLECT_DIR / "prompts.jsonl"
    return [json.loads(x) for x in open(f) if x.strip()] if f.exists() else []


def collect_done() -> list[dict]:
    f = COLLECT_DIR / "collect.jsonl"
    return [json.loads(x) for x in open(f) if x.strip()] if f.exists() else []


def save_turn(turn: dict, pcm: bytes) -> None:
    """Every turn's TV-mic audio and decision, all kept: data to improve speech-to-text and the brain
    (label with tools/review_server.py). One folder per day, ~100 KB a turn."""
    try:
        day = LOG_DIR / time.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        name = time.strftime("%H%M%S-") + uuid.uuid4().hex[:6] + ".wav"
        (day / name).write_bytes(pcm_to_wav(pcm))
        with open(LOG_DIR / "turns.jsonl", "a") as f:
            f.write(json.dumps({**turn, "clip": f"{day.name}/{name}"}, ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("turn log: %s", e)


def pcm_to_wav(pcm: bytes, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


class Whisper:
    """whisper.cpp's server: multipart POST /inference."""

    def __init__(self, url: str, prompt: str):
        self.url, self.prompt = url.rstrip("/"), prompt

    def __call__(self, pcm: bytes) -> str:
        boundary = uuid.uuid4().hex
        fields = {"response_format": "json", "temperature": "0", "language": "en", "prompt": self.prompt}
        body = b""
        for k, v in fields.items():
            body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                 "Content-Type: audio/wav\r\n\r\n").encode() + pcm_to_wav(pcm) + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{self.url}/inference", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            text = json.loads(r.read()).get("text", "").strip()
        return text[len(self.prompt):].strip() if text.startswith(self.prompt) else text


class MoonshineSTT:
    """Fine-tuned Moonshine in-process (onnxruntime): PCM bytes in, text out."""

    def __init__(self, folder: str):
        from moonshine_onnx import Moonshine
        self.m = Moonshine(folder, int8=False)

    def __call__(self, pcm: bytes) -> str:
        import numpy as np
        return self.m(np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768)


class Voices:
    """Each persona's cloned voice: prepared lines come pre-rendered from the GPU (voice/teacher/render_lines.py,
    folder VOICE_CACHE); other text uses the persona's own Piper voice (trained on its cloned voice). Never a
    generic voice: without one, free text is shown on the TV but not spoken."""

    def __init__(self, personas: dict):
        from piper_tts import PiperVoice
        self._load = PiperVoice.load
        self.cache = {}
        self.paths = {pid: p.get("piper", "") for pid, p in personas.items()}  # the persona's own trained voice
        self.dir = Path(os.environ.get("VOICE_CACHE", "voice-cache"))
        index = self.dir / "index.json"
        self.lines = json.loads(index.read_text()) if index.exists() else {}
        log.info("voice cache: %s", {pid: len(v) for pid, v in self.lines.items()})
        for path in set(filter(None, self.paths.values())):  # load now: the first reply should not wait ~1 s
            self.cache[path] = self._load(path)


    def cached(self, pid: str, text: str) -> bool:
        return text in self.lines.get(pid, {})

    def __call__(self, pid: str, text: str) -> bytes:
        name = self.lines.get(pid, {}).get(text)
        if name:
            return (self.dir / pid / name).read_bytes()
        if not self.paths.get(pid):
            return b""  # no character voice for free text yet: show the text, never a generic voice
        path = self.paths[pid]
        if path not in self.cache:
            self.cache[path] = self._load(path)
        return piper_speak.speak(self.cache[path], text)


def random_line(persona: dict, key: str) -> str:
    import random
    return random.choice(persona.get("lines", {}).get(key) or ["Sorry, I can't do that yet."])


def main():
    cfg = brain.load_personas()
    names = sorted({n for p in cfg["persona"].values() for n in p["names"][:2]})
    hint = (", ".join(names) + ". " + ", ".join(brain.APP_NAMES.values()) + ". volume kam kar, awaaz badhao, "
            "khol, kholo, laga, chala, click kar, neeche, upar, aage, peeche, ruko, band kar, dhundo, search kar.")
    stt = MoonshineSTT(os.environ["MOONSHINE"]) if os.environ.get("MOONSHINE") else Whisper(WHISPER_URL, hint)
    mind = brain.Brain(cfg, LLM_URL)
    last_pick: list = []  # [time, title] of the last suggested title
    collect: dict = {"id": None, "until": 0.0, "last": None}  # armed test-set prompt

    def follow_up(text: str) -> str:
        """"play it" (or "yes", "haan chalao") soon after a suggestion means the suggested title."""
        t = text.strip(" .!?")
        if last_pick and t and time.time() - last_pick[0] < PICK_TTL_S and PLAY_IT.fullmatch(t):
            log.info("follow-up %r -> play %s", text, last_pick[1])
            return "play " + last_pick[1]
        return text

    mind.no_rules = True                 # the fine-tuned brain does better without the rule shortcuts
    mind.compact = os.environ.get("COMPACT", "1") == "1"   # compact fine-tunes (lfm350c): short prompt and answer
    mind.prefix_cache = mind.compact     # needs llama-server --slot-save-path
    mind.recap_turns = 3                 # short recap: follow-ups still work, the prompt stays short
    mind.examples = lambda pid: []       # fine-tuned: no few-shot turns, short prompt
    talk = chat.Chat(CHAT_URL, cfg["persona"]) if CHAT_URL else None
    mind.chat_model = talk is not None
    if talk:
        import threading
        threading.Thread(target=talk.warm, daemon=True).start()

    def chat_lines(pid: str, text: str, note: str = ""):
        """The chat model's sentences, minus any it cannot say (Hindi, claims of an action)."""
        try:
            for s in talk.stream(pid, text + note):
                if brain.HINDI.search(s.lower()) or brain.CLAIMS.search(s):
                    log.info("chat line dropped: %r", s)
                    continue
                yield s
        except Exception:  # noqa: BLE001
            log.exception("chat model failed")
    voices = Voices(cfg["persona"])
    tvstate = brain.TvState()
    pool = ThreadPoolExecutor(4)
    search_url = cfg.get("search_url", "")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, b"ok", "text/plain")
            if self.path == "/collect":
                return self._send(200, COLLECT_PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/collect/state":
                body = {"prompts": collect_prompts(), "done": sorted({r["id"] for r in collect_done()}),
                        "armed": collect["id"] if time.time() < collect["until"] else None, "last": collect["last"]}
                return self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path == "/v2/voice":
                return self.voice_v2()
            if self.path in ("/collect/arm", "/collect/off"):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                pid_ = body.get("id") if self.path == "/collect/arm" else None
                if pid_ and not any(p["id"] == pid_ for p in collect_prompts()):
                    return self._send(400, b"unknown prompt", "text/plain")
                collect["id"], collect["until"] = pid_, (time.time() + COLLECT_ARM_S if pid_ else 0.0)
                return self._send(200, b"{}", "application/json")
            if self.path != "/voice":
                return self._send(404, b"not found", "text/plain")
            t0 = time.time()
            if "chunked" in self.headers.get("Transfer-Encoding", ""):
                pcm = read_chunked(self.rfile)
            else:
                pcm = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not pcm:
                return self._send(400, b"no audio", "text/plain")
            host = self.client_address[0]
            t1 = time.time()
            state_f, apps_f = pool.submit(brain.TvState.now, host), pool.submit(tvstate.installed, host)
            heard = stt(pcm)
            t2 = time.time()
            state, apps = state_f.result(), apps_f.result()
            pid, text = mind.pick_persona(heard)
            persona = mind.personas[pid]
            if brain.is_noise(heard):
                d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["none"][0]}
            else:
                try:
                    d = mind.decide(pid, text or heard, list(apps), state)
                except Exception:  # noqa: BLE001
                    log.exception("brain failed")
                    d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["unknown"][0]}
            if d["action"] == "web_search" and search_url:
                try:
                    d["say"] = mind.answer(pid, text, brain.web_search(search_url, d.get("query") or text)) or d["say"]
                except Exception:  # noqa: BLE001
                    log.exception("web search failed")
            t3 = time.time()
            pool.submit(brain.act, host, d, apps, state)
            wav = voices(pid, d["say"])
            t4 = time.time()
            log.info(json.dumps({"upload_s": round(t1 - t0, 2), "stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                 "tts_s": round(t4 - t3, 2), "heard": heard, "persona": pid, **d, "tv": host},
                                ensure_ascii=False))
            self._send(200, wav, "audio/wav", {"X-Transcript": urllib.parse.quote(heard),
                                               "X-Reply": urllib.parse.quote(d["say"])})

        def voice_v2(self):
            """Always answers with JSON and a spoken line, whatever fails inside."""
            try:
                return self._voice_v2()
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:  # noqa: BLE001
                log.exception("voice turn failed")
            import base64
            say = "Something broke on my side. Try again."
            try:
                audio = base64.b64encode(voices(mind.default, say)).decode()
            except Exception:  # noqa: BLE001
                audio = ""
            body = json.dumps({"heard": "", "persona": mind.default, "actions": [], "error": True,
                               "voice": {"text": say, "format": "wav", "audio": audio}}).encode()
            try:
                self._send(200, body, "application/json")
            except OSError:
                pass

        def _voice_v2(self):
            t0 = time.time()
            if "chunked" in self.headers.get("Transfer-Encoding", ""):
                pcm = read_chunked(self.rfile)
            else:
                pcm = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not pcm:
                return self._send(400, b"no audio", "text/plain")
            try:
                tv_state = json.loads(urllib.parse.unquote(self.headers.get("X-TV-State", "")) or "{}")
            except ValueError:
                tv_state = {}
            if collect["id"] and time.time() < collect["until"]:
                return self._collect_turn(pcm, t0)
            apps = brain.apps_from_state(tv_state) or {n: p for p, n in brain.APP_NAMES.items()}
            fg = tv_state.get("foreground", "")
            state = {"screen": brain.APP_NAMES.get(fg) or (fg or "home screen"), "volume": tv_state.get("volume")}
            t1 = time.time()
            heard = stt(pcm)
            t2 = time.time()
            pid, text = mind.pick_persona(heard)
            persona = mind.personas[pid]
            text = follow_up(text or heard)
            if brain.is_noise(heard):
                d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["none"][0]}
            else:
                try:
                    d = mind.decide(pid, text or heard, list(apps), state)
                except Exception:  # noqa: BLE001
                    log.exception("brain failed")
                    d = {"action": "chat", "app": "", "level": 0, "query": "", "say": persona["lines"]["unknown"][0]}
            if d["action"] == "web_search" and search_url:
                try:
                    d["say"] = mind.answer(pid, text, brain.web_search(search_url, d.get("query") or text)) or d["say"]
                except Exception:  # noqa: BLE001
                    log.exception("web search failed")
            actions = brain.plan_actions(d, apps)
            spoken = (text or heard).lower()
            named = d.get("app", "") if any(n in spoken for n in mind.spoken_names(d.get("app") or "-")) else ""
            if d["action"] == "search" and d.get("query") and re.search(r"\btrailers?\b", spoken) \
                    and "YouTube" in apps:  # trailers live on YouTube, not in the streaming apps
                q = re.sub(r"\s*\btrailers?\b", "", d["query"], flags=re.I).strip()
                d["app"], d["query"] = "YouTube", f"{q or d['query']} trailer"
                actions = brain.plan_actions(d, apps)
            elif d["action"] == "search" and d.get("query") and (
                    d.get("app") not in ("YouTube", "YouTube Music") or not named):
                hit = where.find(d["query"], list(apps), named, state["screen"])  # the title page, no search hop
                if hit and apps.get(hit["app"]):
                    d["app"], d["query"] = hit["app"], hit["title"]
                    actions = [{"type": "open_url", "package": apps[hit["app"]], "url": hit["url"]}]
                    opening = persona.get("lines", {}).get("open_app")
                    if opening:
                        import random
                        d["say"] = random.choice(opening).format(app=hit["app"], level=0, query="")
            pick = re.search(r"[Ss]ay play ([^.?!]+)", d.get("say") or "") if d["action"] == "chat" else None
            if pick and cfg.get("picks") and pick.group(1).strip().lower() not in ("it", "that", "this") \
                    and not where.find(pick.group(1).strip(), list(apps)):
                import random  # the brain suggested a title no installed app has (or that does not exist)
                d["say"] = d["say"].replace(pick.group(1).strip(), random.choice(cfg["picks"]))
            pick = re.search(r"[Ss]ay play ([^.?!,]+)", d.get("say") or "") if d["action"] == "chat" else None
            if pick and pick.group(1).strip().lower() not in ("it", "that", "this"):
                last_pick[:] = [time.time(), pick.group(1).strip()]
            elif d["action"] == "chat" and re.search(r"\b(?:[Hh]ow about|[Tt]ry)\s+([A-Z0-9][^,.?!]+)", d.get("say") or ""):
                last_pick[:] = [time.time(), re.search(r"\b(?:[Hh]ow about|[Tt]ry)\s+([A-Z0-9][^,.?!]+)", d["say"]).group(1).strip()]
            if d["action"] == "search" and not voices.cached(pid, d["say"]) and not voices.paths.get(pid) \
                    and persona.get("search_cached"):
                import random
                d["say"] = random.choice(persona["search_cached"])  # the query cannot be pre-rendered
            if d["action"] == "chat" and not voices.cached(pid, d["say"]) and not voices.paths.get(pid) \
                    and GREETING.search(text or heard) and persona.get("lines", {}).get("hello"):
                import random
                d["say"] = random.choice(persona["lines"]["hello"])  # a greeting, in the character's real voice
            if d["action"] in ("open_app", "search") and not actions:  # no app or title understood
                d["say"] = "Which one?" if d["action"] == "open_app" else "What should I search?"
            if d["action"] in NOT_READY and talk:  # nothing can carry it out yet: the character answers instead
                d.update(action="chat", chat_model=True, say="", note=" (The TV cannot do this yet. Say so in character.)")
                actions = []
            elif d["action"] in NOT_READY:  # understood, but nothing can carry it out yet: say so
                d["say"], actions = "Heard you, but I can't do that one yet.", []
            more = iter(())  # further chat sentences, spoken after the first
            if d.get("chat_model") and talk:
                more = chat_lines(pid, text or heard, d.pop("note", ""))
                d["say"] = next(more, "") or random_line(persona, "unknown")
            elif talk:
                talk.note(pid, text or heard, d["say"])
            streaming = self.headers.get("X-Stream") == "1"
            if not streaming:  # old app: one reply with every sentence
                d["say"] = " ".join([d["say"], *more])
            t3 = time.time()
            wav = voices(pid, d["say"])
            t4 = time.time()
            if streaming:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                import base64
                first = {"heard": heard, "persona": pid, "actions": actions,
                         "voice": {"text": d["say"], "format": "wav", "audio": base64.b64encode(wav).decode()},
                         "timing": {"stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                    "tts_s": round(t4 - t3, 2)}}
                self.wfile.write(json.dumps(first, ensure_ascii=False).encode() + b"\n")
                self.wfile.flush()
                for s in more:
                    w = voices(pid, s)
                    self.wfile.write(json.dumps({"voice": {"text": s, "format": "wav",
                                                           "audio": base64.b64encode(w).decode()}}).encode() + b"\n")
                    self.wfile.flush()
                    d["say"] += " " + s
            if d.get("chat_model"):
                m = re.search(r"[Ss]ay play ([^.?!,]+)", d["say"]) or QUOTED.search(d["say"])
                if m and m.group(1).strip().lower() not in ("it", "that", "this"):
                    last_pick[:] = [time.time(), m.group(1).strip()]
                if mind.timeline:
                    mind.timeline[-1][3]["say"] = d["say"]
            turn = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "audio_s": round(len(pcm) / 32000, 2),
                    "upload_s": round(t1 - t0, 2), "stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                    "tts_s": round(t4 - t3, 2), "heard": heard, "persona": pid, "decision": d, "actions": actions,
                    "screen": state["screen"], "cached_voice": voices.cached(pid, d["say"])}
            turn["first_audio_s"] = round(t4 - t1, 2)  # end of upload to the first spoken audio ready
            turn["total_s"] = round(time.time() - t1, 2)
            log.info(json.dumps(turn, ensure_ascii=False))
            save_turn(turn, pcm)
            if streaming:
                return
            import base64
            body = json.dumps({"heard": heard, "persona": pid, "actions": actions,
                               "voice": {"text": d["say"], "format": "wav", "audio": base64.b64encode(wav).decode()},
                               "timing": {"stt_s": round(t2 - t1, 2), "brain_s": round(t3 - t2, 2),
                                          "tts_s": round(t4 - t3, 2)}}, ensure_ascii=False).encode()
            self._send(200, body, "application/json")

        def _collect_turn(self, pcm: bytes, t0: float):
            """Test-set recording: save the clip with the armed prompt's label, run nothing on the TV."""
            label = next((p for p in collect_prompts() if p["id"] == collect["id"]), None)
            collect["id"], collect["until"] = None, 0.0
            t1 = time.time()
            heard = stt(pcm)
            row = {**(label or {}), "heard": heard, "stt_s": round(time.time() - t1, 2),
                   "audio_s": round(len(pcm) / 32000, 2), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            try:
                (COLLECT_DIR / "clips").mkdir(parents=True, exist_ok=True)
                name = f"{row.get('id', 'x')}-{time.strftime('%H%M%S')}.wav"
                (COLLECT_DIR / "clips" / name).write_bytes(pcm_to_wav(pcm))
                row["clip"] = f"clips/{name}"
                with open(COLLECT_DIR / "collect.jsonl", "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError as e:
                log.warning("collect: %s", e)
            collect["last"] = row
            log.info("collect %s heard=%r", row.get("id"), heard)
            body = {"heard": heard, "persona": mind.default, "actions": [],
                    "voice": {"text": "", "format": "wav", "audio": ""}}
            self._send(200, json.dumps(body, ensure_ascii=False).encode(), "application/json")

        def _send(self, code, body, ctype, headers=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    port = int(os.environ.get("PORT", 8765))
    log.info("edge server on :%d (speech %s, llm %s)", port, os.environ.get("MOONSHINE") or WHISPER_URL, LLM_URL)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
