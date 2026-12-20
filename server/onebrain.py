"""Prompt and answer format of the one-model brain (docs/specs/one-model-brain.md).

One fine-tuned small model per turn writes:
    line 1: "chat" for talk only (one token: speech starts sooner), else the action as compact JSON,
            e.g. {"action":"search","app":"Netflix","query":"Dune"}
    then:   what the character says out loud (1 or 2 short sentences)

The conversation is append-only per persona: a fixed system prompt (cached in a slot file), then user and assistant
turns. Each user turn starts with the TV state in brackets, so the fixed prefix never changes.

Training data (voice/teacher/make_evenings.py) and the edge server both build prompts here, so the model sees in
training exactly what it sees on the Pi.
"""

import json

import brain

TOOL_GROUPS = ["apps", "search", "volume", "nav", "playback", "tv_picture", "web"]
ACTIONS = [a for g in TOOL_GROUPS for a in brain.TOOLS[g][0]] + ["chat"]


def system(persona: dict, apps: list[str]) -> str:
    tools = "\n".join(brain.TOOLS[g][1] for g in TOOL_GROUPS)
    style = "\n".join(f'- to "{u}": {a}' for u, a in persona.get("chat_examples", []))
    return (
        f"You are {persona['prompt']}\n"
        "You are the voice of the TV in a home in India. The user speaks English, Hindi or Hinglish. "
        "You answer in English only.\n"
        "First line: chat, or the action as JSON. Then what you say out loud: one or two short sentences, "
        "in character, no emoji, no stage directions.\n"
        "Actions:\n"
        f"{tools}\n"
        "- chat: talk only. Also for anything no action above can do: say so, in character.\n"
        f"Installed apps: {', '.join(sorted(apps))}.\n"
        "To suggest something to watch, name one real title in double quotes.\n"
        "You remember everything said tonight. Each user turn starts with the TV screen and volume in brackets.\n"
        + (f"How you talk, for style only (never said tonight):\n{style}\n" if style else "")
    )


def clock(s: int) -> str:
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def user(text: str, state: dict) -> str:
    vol = state.get("volume")
    parts = [state.get("screen") or "home screen"]
    m = state.get("media") or {}
    if m.get("title") and m.get("state") in ("playing", "paused"):
        parts.append(f"{m['state']} {m['title']} at {clock(int(m.get('position_s') or 0))}")
    parts.append(f"volume {vol if vol is not None else '?'}")
    return f"[{', '.join(parts)}] {text}"


def answer(decision: dict, say: str) -> str:
    d = {"action": decision.get("action") or "chat"}
    if d["action"] == "chat":
        return "chat\n" + say.strip()
    for k in ("app", "level", "query"):
        if decision.get(k) not in (None, "", 0):
            d[k] = decision[k]
    return json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n" + say.strip()


def parse_action(line: str) -> dict:
    """The decision from the first line; chat if it is not valid JSON or names an unknown action."""
    if line.strip() == "chat":
        return {"action": "chat"}
    try:
        d = json.loads(line)
    except ValueError:
        return {"action": "chat"}
    if not isinstance(d, dict) or d.get("action") not in ACTIONS:
        return {"action": "chat"}
    return {"action": d["action"], "app": d.get("app", ""), "level": d.get("level", 0), "query": d.get("query", "")}


def next_state(state: dict, decision: dict) -> dict:
    """What the screen and volume are after an action (good enough for prompts and training data)."""
    s = dict(state)
    a = decision.get("action")
    m = dict(s.get("media") or {})
    if a in ("open_app", "search") and decision.get("app"):
        s["screen"] = decision["app"]
    if a == "search" and decision.get("query"):
        m = {"title": decision["query"], "state": "playing", "position_s": 0}
    elif a in ("open_app", "home", "stop"):
        m = {}
    elif a == "pause" and m:
        m["state"] = "paused"
    elif a == "play" and m:
        m["state"] = "playing"
    elif a == "seek" and m:
        m["position_s"] = max(0, int(m.get("position_s") or 0) + int(decision.get("level") or 0))
    elif a == "seek_to" and m:
        m["position_s"] = int(decision.get("level") or 0)
    if m and m.get("state") == "playing" and a not in ("seek", "seek_to", "search"):
        m["position_s"] = int(m.get("position_s") or 0) + 90  # time passes between turns
    s["media"] = m
    if a == "home":
        s["screen"] = "home screen"
    v = s.get("volume") if isinstance(s.get("volume"), int) else 20
    if a == "volume_up":
        s["volume"] = min(100, v + 5)
    elif a == "volume_down":
        s["volume"] = max(0, v - 5)
    elif a == "volume_set":
        try:
            s["volume"] = int(decision.get("level") or v)
        except (TypeError, ValueError):
            pass
    elif a == "mute":
        s["volume"] = 0
    return s


# ---- runtime on the Pi: one llama-server slot per persona, append-only ----

import hashlib  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

log = logging.getLogger("onebrain")
FORGET_AFTER_S = 1800  # a quiet gap this long starts a new evening
MAX_TURNS = 120        # user+assistant pairs kept; past this, restart with the last KEEP pairs
KEEP = 40
MAX_SENTENCES = 2
SAMPLING = {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.05}
SENTENCE_END = re.compile(r"^(.{8,}?[.!?]+[\"')\]]*)\s+")
QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"'})
NOT_SPOKEN = re.compile(r"[^\w\s.,!?'\"-]")


def clean(text: str) -> str:
    text = re.sub(r"\s*[\u2013\u2014]\s*|\s+-\s+", ", ", text.translate(QUOTES).replace("*", ""))
    return re.sub(r"\s+", " ", NOT_SPOKEN.sub("", text)).strip()


class OneBrain:
    """The fine-tuned model on its own llama-server (--parallel N, --slot-save-path)."""

    def __init__(self, url: str, personas: dict, apps: list[str]):
        self.url = url.rstrip("/").removesuffix("/v1")
        self.personas = personas
        self.apps = sorted(apps)
        self.slots = {pid: i for i, pid in enumerate(personas)}
        self.history: dict[str, list[dict]] = {pid: [] for pid in personas}
        self.last = {pid: 0.0 for pid in personas}
        self.last_action: dict[str, tuple[str, float]] = {}  # each persona's last action and when: "30 more"
        self.fresh = {pid: True for pid in personas}
        self.saved: dict[str, str] = {}

    def prefix(self, pid: str) -> list[dict]:
        return [{"role": "system", "content": system(self.personas[pid], self.apps)}]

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
        slot = self.slots[pid]
        try:
            msgs = [*self.prefix(pid), {"role": "user", "content": "\x01"}]
            prompt = self._post("/apply-template", {"messages": msgs,
                                                    "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
            pre = prompt[:prompt.rfind("\x01")]
            pre = pre[:pre.rfind("<|im_start|>")]
            name = f"one-{pid}-" + hashlib.sha1((self._model() + pre).encode()).hexdigest()[:12] + ".bin"
            if self.saved.get(pid) != name:
                try:
                    self._post(f"/slots/{slot}?action=restore", {"filename": name})
                except Exception:  # noqa: BLE001  first time: read it once and save it
                    self._post("/completion", {"prompt": pre, "n_predict": 0, "cache_prompt": True,
                                               "id_slot": slot}, timeout=180)
                    self._post(f"/slots/{slot}?action=save", {"filename": name})
                self.saved[pid] = name
            self._post(f"/slots/{slot}?action=restore", {"filename": name})
        except Exception as e:  # noqa: BLE001  only slower
            log.warning("slot restore %s: %s", pid, e)

    def warm(self) -> None:
        # At boot or a stack switch the model server may still be loading: wait for it, or every slot stays cold
        for _ in range(180):
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001  not up yet (503 while loading)
                pass
            time.sleep(1)
        for pid in self.personas:
            t = time.time()
            self._restore(pid)
            log.info("one-brain slot %s ready in %.1f s", pid, time.time() - t)

    def reset(self) -> None:
        self.last_action.clear()
        for pid in self.history:
            self.history[pid].clear()
            self.fresh[pid] = True

    def _turns(self, pid: str) -> list[dict]:
        h = self.history[pid]
        if time.time() - self.last[pid] > FORGET_AFTER_S:
            h.clear()
        if len(h) >= 2 * MAX_TURNS:
            del h[:-2 * KEEP]
            self.fresh[pid] = True
        if not h:
            self.fresh[pid] = True
        return h

    def note(self, pid: str, text: str, state: dict, decision: dict, say: str) -> None:
        """A turn the fast parser handled, in the model's own format, so the model knows what happened."""
        h = self._turns(pid)
        h += [{"role": "user", "content": user(text, state)}, {"role": "assistant", "content": answer(decision, say)}]
        self.last[pid] = time.time()

    def amend(self, pid: str, decision: dict, say: str) -> None:
        """Replace the last recorded answer with what the server really did (a parsed "play X" whose title is
        only on a service the user does not pay for: the server asked instead of playing it)."""
        h = self.history.get(pid) or []
        if h and h[-1]["role"] == "assistant":
            h[-1] = {"role": "assistant", "content": answer(decision, say)}

    def turn(self, pid: str, text: str, state: dict):
        """Yields the decision (a dict) as soon as its line is complete, then up to MAX_SENTENCES spoken sentences
        (str). Reads the whole reply so the history holds the model's exact text."""
        h = self._turns(pid)
        if self.fresh[pid]:
            self._restore(pid)
            self.fresh[pid] = False
        u = {"role": "user", "content": user(text, state)}
        body = {"messages": [*self.prefix(pid), *h, u], "id_slot": self.slots[pid], "cache_prompt": True,
                "stream": True, "max_tokens": 90, "chat_template_kwargs": {"enable_thinking": False}, **SAMPLING}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        full, buf, sent, decided = "", "", 0, False
        with urllib.request.urlopen(req, timeout=60) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                try:
                    piece = json.loads(line[5:])["choices"][0]["delta"].get("content") or ""
                except (ValueError, KeyError, IndexError):
                    continue
                full += piece
                if not decided:
                    if "\n" not in full:
                        continue
                    first, buf = full.split("\n", 1)
                    decided = True
                    yield {**parse_action(first.strip()), "raw": first.strip()[:160]}  # raw line: for audits
                    continue
                buf += piece
                while sent < MAX_SENTENCES and (m := SENTENCE_END.match(buf)):
                    s, buf = clean(m.group(1)), buf[m.end():]
                    if s:
                        sent += 1
                        yield s
        if not decided:  # no action line: all of it is speech
            yield {"action": "chat"}
            buf = full
        if sent < MAX_SENTENCES and clean(buf):
            yield clean(buf)
        h += [u, {"role": "assistant", "content": full.strip()}]
        self.last[pid] = time.time()
