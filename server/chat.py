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
         "Stay in character. You remember everything said in this conversation.\nNo stage directions, no actions in words.\n"
         "You are the character, never an AI or an assistant: no \"I'm here to help\", no offers of help.\n"
         "The user is someone else: never call the user by your own name.\n"
         "Answer a question in full, with the answer itself, never only a lead-in.\n"
         "Never suggest a title the user turned down or already watched tonight.\n"
         "In this chat you cannot control the TV: never claim you opened, played or changed anything.\n"
         "To suggest something to watch, name one real English-language title in double quotes, like \"Superbad\".\n"
         "Suggest Hindi or other Indian titles only when the user asks for Hindi, Bollywood or an Indian actor.")
FORGET_AFTER_S = 1800  # a quiet gap this long starts a fresh conversation
MAX_TURNS = 100        # user+assistant pairs kept (~4k tokens); past this, restart with the last KEEP pairs
KEEP = 40
MAX_SENTENCES = 2
SAMPLING = {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.05}  # Liquid AI's settings for LFM2.5
# A sentence ends at ! or ? or a single period; an ellipsis ("10 plus 2 equals... 12") does not end it.
SENTENCE_END = re.compile(r"^(.{8,}?(?:[!?]+|(?<!\.)\.(?!\.))[\"')\]]*)\s+")
RECALL = re.compile(r"\b(first|last|earlier|before|ago|remember|again|recommend\w*|suggest\w*|played|said|asked|told|which|what)\b",
                    re.I)  # a question that may need tonight's titles
TITLE = re.compile(r'"([^"]{2,40}?)[.,!?]?"')  # a quoted title, not a quoted sentence
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
NOT_SPOKEN = re.compile(r"[^\w\s.,!?'\"-]")  # emoji, markdown, symbols the voice cannot say


def clean(text: str) -> str:
    text = text.translate(QUOTES)
    text = re.sub(r"\s*[\u2013\u2014]\s*|\s+-\s+", ", ", text.replace("*", ""))  # a dash is a pause, not a join
    return re.sub(r"\s+", " ", NOT_SPOKEN.sub("", text)).strip()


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
        self.suggested: dict[str, list[str]] = {pid: [] for pid in personas}  # titles each persona suggested
        self.played: list[str] = []  # titles the TV put on
        self.slot_dir_ok = slot_dir_ok

    def system(self, pid: str) -> str:
        lore = self.personas[pid].get("lore")  # facts of the character's life, for questions about it
        return f"You are {self.personas[pid]['prompt']}\n" + (f"Your life: {lore}\n" if lore else "") + RULES

    def prefix(self, pid: str) -> list[dict]:
        """The system prompt, with the persona's example replies as plain lines. Not as user/assistant turns: the
        model then takes them for things said tonight ("your last question was about pizza"). Fixed per persona,
        so it lives in the saved slot."""
        ex = self.personas[pid].get("chat_examples", [])
        text = self.system(pid)
        if ex:  # each line with what it answers: a bare line gets reused for any question
            text += ("\nHow you talk, for style only. These were never said in this conversation; never repeat them "
                     "word for word:\n" + "\n".join(f'- to "{u}": {a}' for u, a in ex))
        return [{"role": "system", "content": text}]

    def _post(self, path: str, body: dict, timeout: float = 30) -> dict:
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def _model(self) -> str:
        """The served model file: part of the slot file name, so one model never loads another's saved state."""
        if not getattr(self, "_model_path", ""):
            with urllib.request.urlopen(self.url + "/props", timeout=10) as r:
                self._model_path = json.loads(r.read()).get("model_path", "")
        return self._model_path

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
            name = f"chat-{pid}-" + hashlib.sha1((self._model() + prefix).encode()).hexdigest()[:12] + ".bin"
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
            self.suggested[pid].clear()
        return h

    def facts(self, pid: str, text: str) -> str:
        """Tonight's titles, added to a question that may ask about them. A 1.2B model often picks the wrong one
        out of a long chat; a short list next to the question it reads well."""
        if not RECALL.search(text) or not (self.suggested[pid] or self.played):
            return ""
        out = []
        if self.suggested[pid]:
            out.append("you suggested, in order: " + ", ".join(self.suggested[pid]))
        if self.played:
            out.append("the TV played, in order: " + ", ".join(self.played))
        return " (Facts: " + "; ".join(out) + ".)"

    def note(self, pid: str, user: str, said: str, played: str = "") -> None:
        """A command turn (handled without this model), so chat knows what happened."""
        h = self._turns(pid)
        if played:
            self.played.append(played)
        h += [{"role": "user", "content": user}, {"role": "assistant", "content": said}]
        self.last[pid] = time.time()

    def stream(self, pid: str, text: str):
        """Yields up to MAX_SENTENCES cleaned sentences as they complete. Reads the whole reply so the history
        holds the model's exact text (any change would break the append-only cache)."""
        h = self._turns(pid)
        if self.fresh[pid]:
            self._restore(pid)
            self.fresh[pid] = False
        text += self.facts(pid, text)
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
        for t in TITLE.findall(full.translate(QUOTES)):
            if len(t.split()) <= 6 and t not in self.suggested[pid]:
                self.suggested[pid].append(t)
        self.last[pid] = time.time()
