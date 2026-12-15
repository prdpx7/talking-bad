"""Chat replies from a separate instruct model (LFM2.5-1.2B-Instruct on its own llama-server).

The command brain (brain.py, a 350M fine-tune) decides the action. When it says "chat", the reply comes from here.

- One llama-server slot per persona (--parallel N), so each character's conversation stays in RAM.
- Each conversation is append-only: system prompt, then verbatim user and assistant turns. The server then only
  reads the new turn. Hybrid models (LFM2) cannot roll their cache back, so a conversation that restarts (idle
  timeout, too long) restores the persona's saved system-prompt slot (--slot-save-path) instead of re-reading it.
- Replies stream: each complete sentence is yielded as soon as it ends, so speech can start on the first one.
"""

import hashlib
import json
import logging
import re
import time
import urllib.request

log = logging.getLogger("chat")

RULES = ("You are the voice of the TV in a home in India. The user speaks English or Hinglish. Reply in English only.\n"
         "No emojis. Plain spoken dialogue only. Max 2 short sentences.\n"
         "Stay in character. Use the conversation so far: if asked what you or the user said earlier, say it exactly.\n"
         "In this chat you cannot control the TV: never claim you opened, played or changed anything.\n"
         "To suggest something to watch, name one real title.")
FORGET_AFTER_S = 600   # a quiet gap this long starts a fresh conversation
MAX_TURNS = 8          # user+assistant pairs kept; past this, restart with the last KEEP pairs
KEEP = 2
MAX_SENTENCES = 2
SAMPLING = {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.05}  # Liquid AI's settings for LFM2.5
SENTENCE_END = re.compile(r"^(.{8,}?[.!?]+[\"')\]]*)\s+")
NOT_SPOKEN = re.compile(r"[^\w\s.,!?'\"-]")  # emoji, markdown, symbols the voice cannot say


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", NOT_SPOKEN.sub("", text.replace("*", ""))).strip()


class Chat:
    def __init__(self, url: str, personas: dict, slot_dir_ok: bool = True):
        self.url = url.rstrip("/")
        if self.url.endswith("/v1"):
            self.url = self.url[:-3]
        self.personas = personas
        self.slots = {pid: i for i, pid in enumerate(personas)}
        self.history: dict[str, list[dict]] = {pid: [] for pid in personas}
        self.last: dict[str, float] = {pid: 0.0 for pid in personas}
        self.fresh: dict[str, bool] = {pid: True for pid in personas}  # next request restores the system slot
        self.saved: dict[str, str] = {}
        self.slot_dir_ok = slot_dir_ok

    def system(self, pid: str) -> str:
        return f"You are {self.personas[pid]['prompt']}\n{RULES}"

    def prefix(self, pid: str) -> list[dict]:
        """System prompt plus the persona's example exchanges as real turns (a small model copies a turn format
        far better than a description of one). Fixed per persona, so it lives in the saved slot."""
        ex = [m for u, a in self.personas[pid].get("chat_examples", [])
              for m in ({"role": "user", "content": u}, {"role": "assistant", "content": a})]
        return [{"role": "system", "content": self.system(pid)}, *ex]

    def _post(self, path: str, body: dict, timeout: float = 30) -> dict:
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def _restore(self, pid: str) -> None:
        """Loads the persona's system prompt into its slot from disk, saving it the first time."""
        if not self.slot_dir_ok:
            return
        slot = self.slots[pid]
        try:
            msgs = [*self.prefix(pid), {"role": "user", "content": "\x01"}]
            prompt = self._post("/apply-template", {"messages": msgs})["prompt"]
            prefix = prompt[:prompt.rfind("\x01")]
            prefix = prefix[:prefix.rfind("<|im_start|>")] if "<|im_start|>" in prefix else prefix
            name = f"chat-{pid}-" + hashlib.sha1(prefix.encode()).hexdigest()[:12] + ".bin"
            if self.saved.get(pid) != name:
                try:
                    self._post(f"/slots/{slot}?action=restore", {"filename": name})
                except Exception:  # noqa: BLE001  first time: read it once and save it
                    self._post("/completion", {"prompt": prefix, "n_predict": 0, "cache_prompt": True,
                                               "id_slot": slot}, timeout=120)
                    self._post(f"/slots/{slot}?action=save", {"filename": name})
                self.saved[pid] = name
            self._post(f"/slots/{slot}?action=restore", {"filename": name})
        except Exception as e:  # noqa: BLE001  only slower
            log.warning("chat slot restore %s: %s", pid, e)

    def warm(self) -> None:
        for pid in self.personas:
            t = time.time()
            self._restore(pid)
            log.info("chat slot %s ready in %.1f s", pid, time.time() - t)

    def _turns(self, pid: str) -> list[dict]:
        """The persona's history, restarted after a quiet gap or when too long."""
        h = self.history[pid]
        if time.time() - self.last[pid] > FORGET_AFTER_S:
            h.clear()
        if len(h) >= 2 * MAX_TURNS:
            del h[:-2 * KEEP]
            self.fresh[pid] = True
        if not h:
            self.fresh[pid] = True
        return h

    def note(self, pid: str, user: str, said: str) -> None:
        """A command turn (handled without this model), so chat knows what happened."""
        h = self._turns(pid)
        h += [{"role": "user", "content": user}, {"role": "assistant", "content": said}]
        self.last[pid] = time.time()

    def stream(self, pid: str, text: str):
        """Yields up to MAX_SENTENCES cleaned sentences as they complete. Reads the whole reply so the history
        holds the model's exact text (any change would break the append-only cache)."""
        h = self._turns(pid)
        if self.fresh[pid]:
            self._restore(pid)
            self.fresh[pid] = False
        msgs = [*self.prefix(pid), *h, {"role": "user", "content": text}]
        body = {"messages": msgs, "id_slot": self.slots[pid], "cache_prompt": True, "stream": True,
                "max_tokens": 60, **SAMPLING}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        full, buf, sent = "", "", 0
        with urllib.request.urlopen(req, timeout=30) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                try:
                    piece = json.loads(line[5:])["choices"][0]["delta"].get("content") or ""
                except (ValueError, KeyError, IndexError):
                    continue
                full += piece
                buf += piece
                while sent < MAX_SENTENCES and (m := SENTENCE_END.match(buf)):
                    s, buf = clean(m.group(1)), buf[m.end():]
                    if s:
                        sent += 1
                        yield s
        if sent < MAX_SENTENCES and clean(buf):
            yield clean(buf)
        h += [{"role": "user", "content": text}, {"role": "assistant", "content": full.strip()}]
        self.last[pid] = time.time()
